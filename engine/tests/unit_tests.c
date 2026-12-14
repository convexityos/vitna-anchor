/**
 * unit_tests.c - Tests for the engine's parts, each against an independent
 * statement of what it should compute: published test vectors, a formula
 * evaluated in double precision, or a small input worked by hand.
 *
 * The forward pass as a whole is tested against the pinned reference by
 * tests/reference.test.mjs. These tests cover the pieces, including those
 * the forward pass does not use yet.
 *
 * Exit status 0 when every check passes.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "api.h"
#include "chat.h"
#include "convert.h"
#include "crypto.h"
#include "exact.h"
#include "expert_stream.h"
#include "gguf.h"
#include "gpu_plan.h"
#include "json.h"
#include "jsonpfx.h"
#include "jsonschema.h"
#include "kernels.h"
#include "kv_cache.h"
#include "model.h"
#include "ops.h"
#include "quant.h"
#include "radix_kv.h"
#include "safetensors.h"
#include "sampler.h"
#include "strbuf.h"
#include "tokenizer.h"
#include "unicode.h"
#include "pool.h"
#include "warp.h"

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        g_checks++;                                                         \
        if (!(cond)) {                                                      \
            g_failures++;                                                   \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);            \
            fprintf(stderr, __VA_ARGS__);                                   \
            fputc('\n', stderr);                                            \
        }                                                                   \
    } while (0)

/* A deterministic generator for test data. */
static uint64_t g_rng = 0x2545F4914F6CDD1DULL;
static uint32_t rnd_u32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static float rnd_f(float lo, float hi) {
    return lo + (hi - lo) * (float)(rnd_u32() & 0xFFFFFF) / (float)0x1000000;
}

static bool write_file(const char* path, const void* data, size_t n) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    bool ok = fwrite(data, 1, n, f) == n;
    fclose(f);
    return ok;
}

/* --- JSON as Python writes it (chat.h, gate A11) --- */

static void test_py_json(void) {
    /* Each as Python's repr printed it, which reads back to the same double,
     * which the engine must print the same: the shortest round trip, fixed
     * from 1e-4 to below 1e16 with a ".0" when whole, exponents of two digits
     * or more otherwise. */
    static const char* const reprs[] = {
        "0.1", "0.3333333333333333", "0.6666666666666666", "1e+16", "1000000000000000.0", "123456789.123", "5e-324",
        "1.7976931348623157e+308", "9007199254740992.0", "9007199254740994.0", "0.0001", "1e-05", "-1.5e-07", "1e+22", "1e+21",
        "1.2345678901234567e+19", "3.14159", "100.0", "-0.0", "1e+100", "1.5e-300", "0.30000000000000004", "12345678000000.0",
        "4.35", "2.675", "1e-07", "1.23e-18", "0.0",
    };
    char buf[48];
    for (size_t i = 0; i < sizeof(reprs) / sizeof(reprs[0]); i++) {
        vitna_py_float_repr(strtod(reprs[i], NULL), buf, sizeof(buf));
        CHECK(strcmp(buf, reprs[i]) == 0, "repr of %s: %s", reprs[i], buf);
    }

    /* Numbers keep what the document wrote: 1 an int, 1.0 a float. */
    const char* doc_text = "{\"a\": [1, 1.0, -0, -0.0, 1e2, 1E-7, 12345678901234567890, 2.50], \"s\": \"q\\\"b\\\\n\\n\\t\\u0001\\u007f\\u00e9\", "
                           "\"d\": 1, \"d\": 2, \"e\": {}}";
    char err[160];
    vitna_json_doc_t* doc = vitna_json_parse(doc_text, strlen(doc_text), err, sizeof(err));
    CHECK(doc != NULL, "parses: %s", err);
    if (doc) {
        vitna_strbuf_t sb;
        vitna_sb_init(&sb);
        vitna_json_write_py(&sb, vitna_json_root(doc));
        /* What json.dumps(json.loads(doc_text), ensure_ascii=False) gives,
         * a repeated key where it first came with its last value. */
        const char* want = "{\"a\": [1, 1.0, 0, -0.0, 100.0, 1e-07, 12345678901234567890, 2.5], \"s\": \"q\\\"b\\\\n\\n\\t\\u0001\x7f\xc3\xa9\", "
                           "\"d\": 2, \"e\": {}}";
        CHECK(sb.ok && strcmp(sb.data, want) == 0, "written as Python writes it: %s", sb.data);
        vitna_sb_free(&sb);
        vitna_json_free(doc);
    }
}

/* --- A reply in Qwen3's format, read back (chat.h) --- */

typedef struct {
    char reasoning[512], text[512], calls[1024];
    size_t r, t, c;
} reply_seen_t;

static void reply_collect(void* ctx, const vitna_reply_part_t* part) {
    reply_seen_t* s = (reply_seen_t*)ctx;
    if (part->kind == VITNA_REPLY_REASONING) {
        s->r += (size_t)snprintf(s->reasoning + s->r, sizeof(s->reasoning) - s->r, "%.*s", (int)part->len, part->data);
    } else if (part->kind == VITNA_REPLY_TEXT) {
        s->t += (size_t)snprintf(s->text + s->t, sizeof(s->text) - s->t, "%.*s", (int)part->len, part->data);
    } else {
        s->c += (size_t)snprintf(s->calls + s->c, sizeof(s->calls) - s->c, "%.*s(%.*s);", (int)part->len, part->data, (int)part->args_len,
                                 part->args);
    }
}

static void check_reply(const char* name, bool think, bool tools, const char* reply, const char* reasoning, const char* text, const char* calls) {
    /* Whole, and a byte at a time as a stream would feed it: the same parts. */
    for (int bytewise = 0; bytewise < 2; bytewise++) {
        reply_seen_t s;
        memset(&s, 0, sizeof(s));
        vitna_reply_parser_t rp;
        vitna_reply_init(&rp, think, tools);
        const size_t n = strlen(reply);
        if (bytewise) {
            for (size_t k = 1; k <= n; k++) vitna_reply_feed(&rp, reply, k, false, reply_collect, &s);
        }
        vitna_reply_feed(&rp, reply, n, true, reply_collect, &s);
        CHECK(strcmp(s.reasoning, reasoning) == 0, "%s (%s): reasoning [%s]", name, bytewise ? "bytewise" : "whole", s.reasoning);
        CHECK(strcmp(s.text, text) == 0, "%s (%s): text [%s]", name, bytewise ? "bytewise" : "whole", s.text);
        CHECK(strcmp(s.calls, calls) == 0, "%s (%s): calls [%s]", name, bytewise ? "bytewise" : "whole", s.calls);
    }
}

static void test_reply_parser(void) {
    check_reply("think and text", true, false, "<think>\nLet me think.\n\nTwice.\n</think>\n\nThe answer is 42.", "Let me think.\n\nTwice.",
                "The answer is 42.", "");
    check_reply("no think in the reply", true, false, "Just text.", "", "Just text.", "");
    check_reply("think off reads tags as text", false, false, "<think>x</think>y", "", "<think>x</think>y", "");
    check_reply("a call after reasoning", true, true,
                "<think>\nNeed the weather.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>",
                "Need the weather.", "", "get_weather({\"location\": \"Paris\"});");
    check_reply("text, then two calls", false, true,
                "Let me check.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1.0}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": "
                "\"{\\\"y\\\": [1, 2]}\"}\n</tool_call>",
                "", "Let me check.", "a({\"x\": 1.0});b({\"y\": [1, 2]});");
    check_reply("a call never closed is text", false, true, "Hi\n<tool_call>\n{\"name\": \"x\"", "", "Hi<tool_call>\n{\"name\": \"x\"", "");
    check_reply("a call that is not JSON is text", false, true, "<tool_call>\nnot json\n</tool_call>", "", "<tool_call>\nnot json\n</tool_call>", "");
    check_reply("without tools a call is text", false, false, "<tool_call>\n{\"name\": \"a\"}\n</tool_call>", "",
                "<tool_call>\n{\"name\": \"a\"}\n</tool_call>", "");
    check_reply("newlines inside and at the end of text stay", false, true, "a\n\nb\n", "", "a\n\nb\n", "");
    check_reply("missing arguments are {}", false, true, "<tool_call>{\"name\": \"now\"}</tool_call>", "", "", "now({});");
    check_reply("text after the calls", false, true, "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\nDone.", "", "Done.", "a({});");
    check_reply("a lone < is text", true, true, "<b>bold</b> <", "", "<b>bold</b> <", "");
}

/* --- Requests of three shapes as one (convert.h) --- */

typedef bool (*convert_fn)(const vitna_json_value_t* req, vitna_chat_request_t* cr);

/* A request converted: its messages and tools as the template will read them, worked by hand. */
static void check_convert(const char* name, convert_fn fn, const char* req, const char* messages, const char* tools, vitna_tool_choice_t choice,
                          int thinking, bool cont) {
    char err[160];
    vitna_json_doc_t* doc = vitna_json_parse(req, strlen(req), err, sizeof(err));
    CHECK(doc != NULL, "%s: the request parses: %s", name, err);
    if (!doc) return;
    vitna_chat_request_t cr;
    vitna_chat_request_init(&cr);
    const bool ok = fn(vitna_json_root(doc), &cr);
    CHECK(ok, "%s: converts, not refused at %s: %s", name, cr.param, cr.message);
    if (ok) {
        CHECK(strcmp(cr.messages.data, messages) == 0, "%s: messages\n  got  %s\n  want %s", name, cr.messages.data, messages);
        CHECK(strcmp(cr.tools.data ? cr.tools.data : "", tools) == 0, "%s: tools\n  got  %s\n  want %s", name, cr.tools.data ? cr.tools.data : "", tools);
        CHECK(cr.tool_choice == choice, "%s: tool_choice %d", name, (int)cr.tool_choice);
        CHECK(cr.enable_thinking == thinking, "%s: enable_thinking %d", name, cr.enable_thinking);
        CHECK(cr.continue_final == cont, "%s: continue_final %d", name, (int)cr.continue_final);
        /* What it gives, the template renders. */
        vitna_json_doc_t* md = vitna_json_parse(cr.messages.data, cr.messages.len, err, sizeof(err));
        vitna_json_doc_t* td = cr.tools.len ? vitna_json_parse(cr.tools.data, cr.tools.len, err, sizeof(err)) : NULL;
        vitna_strbuf_t prompt;
        vitna_sb_init(&prompt);
        CHECK(md && (td || !cr.tools.len) &&
                  vitna_chat_qwen3(&prompt, vitna_json_root(md), td ? vitna_json_root(td) : NULL, cr.enable_thinking, !cr.continue_final, err, sizeof(err)),
              "%s: the template renders it", name);
        vitna_sb_free(&prompt);
        vitna_json_free(md);
        vitna_json_free(td);
    }
    vitna_chat_request_free(&cr);
    vitna_json_free(doc);
}

static void check_refused(const char* name, convert_fn fn, const char* req, const char* param, bool unsupported) {
    char err[160];
    vitna_json_doc_t* doc = vitna_json_parse(req, strlen(req), err, sizeof(err));
    CHECK(doc != NULL, "%s: the request parses: %s", name, err);
    if (!doc) return;
    vitna_chat_request_t cr;
    vitna_chat_request_init(&cr);
    const bool ok = fn(vitna_json_root(doc), &cr);
    CHECK(!ok, "%s: refused", name);
    CHECK(strcmp(cr.param, param) == 0, "%s: refused at %s, not %s (%s)", name, cr.param, param, cr.message);
    CHECK(cr.unsupported == unsupported, "%s: refused as %s: %s", name, cr.unsupported ? "unsupported" : "malformed", cr.message);
    CHECK(cr.message[0] != '\0', "%s: says why", name);
    vitna_chat_request_free(&cr);
    vitna_json_free(doc);
}

static void test_convert(void) {
    /* OpenAI's chat: parts joined, developer as system, a call's string of
     * JSON read as its object, the tool rewritten in the order the model
     * was trained on, and vLLM's switch for thinking. */
    check_convert("chat", vitna_convert_chat,
                  "{\"messages\": [{\"role\": \"developer\", \"content\": [{\"type\": \"text\", \"text\": \"Be brief.\"}, {\"type\": \"text\", \"text\": "
                  "\"Use tools.\"}]}, {\"role\": \"user\", \"content\": \"Weather?\"}, {\"role\": \"assistant\", \"content\": null, \"reasoning_content\": "
                  "\"Need it.\", \"tool_calls\": [{\"id\": \"c1\", \"type\": \"function\", \"function\": {\"name\": \"w\", \"arguments\": "
                  "\"{\\\"city\\\":\\\"Paris\\\",\\\"n\\\":1.0}\"}}]}, {\"role\": \"tool\", \"tool_call_id\": \"c1\", \"content\": \"Sunny\"}], "
                  "\"tools\": [{\"type\": \"function\", \"function\": {\"parameters\": {\"type\": \"object\"}, \"name\": \"w\", \"strict\": true, "
                  "\"description\": \"Weather\"}}], \"tool_choice\": \"auto\", \"chat_template_kwargs\": {\"enable_thinking\": false}}",
                  "[{\"role\": \"system\", \"content\": \"Be brief.\\nUse tools.\"}, {\"role\": \"user\", \"content\": \"Weather?\"}, {\"role\": "
                  "\"assistant\", \"content\": \"\", \"reasoning_content\": \"Need it.\", \"tool_calls\": [{\"id\": \"c1\", \"type\": \"function\", "
                  "\"function\": {\"name\": \"w\", \"arguments\": {\"city\": \"Paris\", \"n\": 1.0}}}]}, {\"role\": \"tool\", \"content\": \"Sunny\", "
                  "\"tool_call_id\": \"c1\"}]",
                  "[{\"type\": \"function\", \"function\": {\"name\": \"w\", \"description\": \"Weather\", \"parameters\": {\"type\": \"object\"}}}]",
                  VITNA_TOOLS_AUTO, 0, false);
    check_convert("chat, a string of arguments that is not an object stays a string", vitna_convert_chat,
                  "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}, {\"role\": \"assistant\", \"tool_calls\": [{\"function\": {\"name\": \"f\", "
                  "\"arguments\": \"not json\"}}, {\"function\": {\"name\": \"g\", \"arguments\": \"\"}}]}], \"reasoning_effort\": \"high\"}",
                  "[{\"role\": \"user\", \"content\": \"x\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"id\": \"\", \"type\": "
                  "\"function\", \"function\": {\"name\": \"f\", \"arguments\": \"not json\"}}, {\"id\": \"\", \"type\": \"function\", \"function\": "
                  "{\"name\": \"g\", \"arguments\": {}}}]}]",
                  "", VITNA_TOOLS_AUTO, 1, false);

    /* Anthropic's Messages: system blocks joined, consecutive user messages
     * one turn, thinking as reasoning, a tool use's input as its arguments,
     * tool results before the text that follows them, a turn of results
     * alone with no user message after it. */
    check_convert("messages", vitna_convert_messages,
                  "{\"system\": [{\"type\": \"text\", \"text\": \"You are X.\"}, {\"type\": \"text\", \"text\": \"Be careful.\", \"cache_control\": "
                  "{\"type\": \"ephemeral\"}}], \"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"user\", \"content\": [{\"type\": "
                  "\"text\", \"text\": \"List files.\"}]}, {\"role\": \"assistant\", \"content\": [{\"type\": \"thinking\", \"thinking\": \"Use ls.\", "
                  "\"signature\": \"s\"}, {\"type\": \"text\", \"text\": \"Listing.\"}, {\"type\": \"tool_use\", \"id\": \"toolu_1\", \"name\": \"bash\", "
                  "\"input\": {\"cmd\": \"ls\", \"n\": 2}}]}, {\"role\": \"user\", \"content\": [{\"type\": \"tool_result\", \"tool_use_id\": \"toolu_1\", "
                  "\"content\": [{\"type\": \"text\", \"text\": \"a.txt\"}, {\"type\": \"text\", \"text\": \"b.txt\"}]}, {\"type\": \"text\", \"text\": "
                  "\"Now?\"}]}, {\"role\": \"assistant\", \"content\": [{\"type\": \"tool_use\", \"id\": \"toolu_2\", \"name\": \"bash\", \"input\": "
                  "{\"cmd\": \"pwd\"}}]}, {\"role\": \"user\", \"content\": [{\"type\": \"tool_result\", \"tool_use_id\": \"toolu_2\", \"content\": "
                  "\"/home\", \"is_error\": false}]}], \"tools\": [{\"name\": \"bash\", \"description\": \"Run\", \"input_schema\": {\"type\": \"object\", "
                  "\"properties\": {\"cmd\": {\"type\": \"string\"}}}, \"cache_control\": {\"type\": \"ephemeral\"}}], \"tool_choice\": {\"type\": "
                  "\"any\"}, \"thinking\": {\"type\": \"enabled\", \"budget_tokens\": 1024}, \"max_tokens\": 100}",
                  "[{\"role\": \"system\", \"content\": \"You are X.\\nBe careful.\"}, {\"role\": \"user\", \"content\": \"Hi\\nList files.\"}, {\"role\": "
                  "\"assistant\", \"content\": \"Listing.\", \"reasoning_content\": \"Use ls.\", \"tool_calls\": [{\"id\": \"toolu_1\", \"type\": "
                  "\"function\", \"function\": {\"name\": \"bash\", \"arguments\": {\"cmd\": \"ls\", \"n\": 2}}}]}, {\"role\": \"tool\", \"content\": "
                  "\"a.txt\\nb.txt\", \"tool_call_id\": \"toolu_1\"}, {\"role\": \"user\", \"content\": \"Now?\"}, {\"role\": \"assistant\", \"content\": "
                  "\"\", \"tool_calls\": [{\"id\": \"toolu_2\", \"type\": \"function\", \"function\": {\"name\": \"bash\", \"arguments\": {\"cmd\": "
                  "\"pwd\"}}}]}, {\"role\": \"tool\", \"content\": \"/home\", \"tool_call_id\": \"toolu_2\"}]",
                  "[{\"type\": \"function\", \"function\": {\"name\": \"bash\", \"description\": \"Run\", \"parameters\": {\"type\": \"object\", "
                  "\"properties\": {\"cmd\": {\"type\": \"string\"}}}}}]",
                  VITNA_TOOLS_REQUIRED, 1, false);
    check_convert("messages, a prefill to continue and no thinking unless asked", vitna_convert_messages,
                  "{\"messages\": [{\"role\": \"user\", \"content\": \"Say hi.\"}, {\"role\": \"assistant\", \"content\": [{\"type\": \"text\", \"text\": "
                  "\"Hi\"}]}], \"tool_choice\": {\"type\": \"none\"}}",
                  "[{\"role\": \"user\", \"content\": \"Say hi.\"}, {\"role\": \"assistant\", \"content\": \"Hi\"}]", "", VITNA_TOOLS_NONE, 0, true);

    /* OpenAI's Responses: instructions first, developer as system, a
     * reasoning item with the call after it, the call's output, an
     * assistant message, and an effort that turns thinking on. */
    check_convert("responses", vitna_convert_responses,
                  "{\"instructions\": \"Be terse.\", \"input\": [{\"role\": \"developer\", \"content\": \"Rules.\"}, {\"type\": \"message\", \"role\": "
                  "\"user\", \"content\": [{\"type\": \"input_text\", \"text\": \"Run ls\"}]}, {\"type\": \"reasoning\", \"id\": \"rs_1\", \"summary\": [], "
                  "\"content\": [{\"type\": \"reasoning_text\", \"text\": \"Call shell.\"}]}, {\"type\": \"function_call\", \"id\": \"fc_1\", \"call_id\": "
                  "\"call_1\", \"name\": \"shell\", \"arguments\": \"{\\\"command\\\":[\\\"ls\\\"]}\"}, {\"type\": \"function_call_output\", \"call_id\": "
                  "\"call_1\", \"output\": \"a.txt\"}, {\"type\": \"message\", \"role\": \"assistant\", \"content\": [{\"type\": \"output_text\", \"text\": "
                  "\"One file.\"}]}, {\"role\": \"user\", \"content\": \"Thanks\"}], \"tools\": [{\"type\": \"function\", \"name\": \"shell\", "
                  "\"description\": \"Run a command\", \"strict\": false, \"parameters\": {\"type\": \"object\"}}], \"tool_choice\": {\"type\": "
                  "\"function\", \"name\": \"shell\"}, \"reasoning\": {\"effort\": \"low\"}}",
                  "[{\"role\": \"system\", \"content\": \"Be terse.\"}, {\"role\": \"system\", \"content\": \"Rules.\"}, {\"role\": \"user\", \"content\": "
                  "\"Run ls\"}, {\"role\": \"assistant\", \"content\": \"\", \"reasoning_content\": \"Call shell.\", \"tool_calls\": [{\"id\": \"call_1\", "
                  "\"type\": \"function\", \"function\": {\"name\": \"shell\", \"arguments\": {\"command\": [\"ls\"]}}}]}, {\"role\": \"tool\", "
                  "\"content\": \"a.txt\", \"tool_call_id\": \"call_1\"}, {\"role\": \"assistant\", \"content\": \"One file.\"}, {\"role\": \"user\", "
                  "\"content\": \"Thanks\"}]",
                  "[{\"type\": \"function\", \"function\": {\"name\": \"shell\", \"description\": \"Run a command\", \"parameters\": {\"type\": "
                  "\"object\"}}}]",
                  VITNA_TOOLS_NAMED, 1, false);
    check_convert("responses, a string of input", vitna_convert_responses, "{\"input\": \"Hello\", \"reasoning\": {\"effort\": \"minimal\"}}",
                  "[{\"role\": \"user\", \"content\": \"Hello\"}]", "", VITNA_TOOLS_AUTO, 0, false);
    /* Codex's tools: a namespace's functions offered as functions, and the
     * hosted web search left out and named. */
    {
        const char* req = "{\"input\": \"x\", \"tools\": [{\"type\": \"function\", \"name\": \"exec_command\", \"parameters\": {}}, {\"type\": \"namespace\", "
                          "\"name\": \"multi_agent_v1\", \"description\": \"Agents.\", \"tools\": [{\"type\": \"function\", \"name\": \"spawn_agent\", "
                          "\"parameters\": {}}]}, {\"type\": \"web_search\", \"external_web_access\": false}], \"tool_choice\": {\"type\": \"function\", "
                          "\"name\": \"spawn_agent\"}}";
        check_convert("responses, a namespace and a hosted tool", vitna_convert_responses, req, "[{\"role\": \"user\", \"content\": \"x\"}]",
                      "[{\"type\": \"function\", \"function\": {\"name\": \"exec_command\", \"parameters\": {}}}, {\"type\": \"function\", \"function\": "
                      "{\"name\": \"spawn_agent\", \"parameters\": {}}}]",
                      VITNA_TOOLS_NAMED, -1, false);
        char err[160];
        vitna_json_doc_t* doc = vitna_json_parse(req, strlen(req), err, sizeof(err));
        vitna_chat_request_t cr;
        vitna_chat_request_init(&cr);
        CHECK(doc && vitna_convert_responses(vitna_json_root(doc), &cr) && strcmp(cr.ignored, "tools.2.web_search") == 0, "the hosted tool is named: %s",
              cr.ignored);
        const vitna_json_value_t* tools = doc ? vitna_json_get(vitna_json_root(doc), "tools") : NULL;
        const vitna_json_value_t* ns = vitna_responses_namespace(tools, "spawn_agent", 11);
        CHECK(ns && strcmp(ns->u.string.ptr, "multi_agent_v1") == 0, "a namespace's function is found in it");
        CHECK(vitna_responses_namespace(tools, "exec_command", 12) == NULL, "a function at the top has no namespace");
        vitna_chat_request_free(&cr);
        vitna_json_free(doc);
    }

    /* Refused: what the model cannot read, or the request does not say. */
    check_refused("chat, an image", vitna_convert_chat,
                  "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"x\"}}]}]}", "messages[0]", true);
    check_refused("chat, a name", vitna_convert_chat, "{\"messages\": [{\"role\": \"user\", \"name\": \"ann\", \"content\": \"x\"}]}", "messages[0]",
                  true);
    check_refused("chat, a named tool not among the tools", vitna_convert_chat,
                  "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"a\"}}], "
                  "\"tool_choice\": {\"type\": \"function\", \"function\": {\"name\": \"b\"}}}",
                  "tool_choice", false);
    check_refused("chat, required without tools", vitna_convert_chat, "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"tool_choice\": \"required\"}",
                  "tool_choice", false);
    check_refused("chat, functions", vitna_convert_chat, "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"functions\": [{\"name\": \"f\"}]}",
                  "functions", true);
    check_refused("messages, an image", vitna_convert_messages,
                  "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"image\", \"source\": {\"type\": \"base64\"}}]}]}", "messages.0.content.0",
                  true);
    check_refused("messages, Anthropic's own tool", vitna_convert_messages,
                  "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"tools\": [{\"type\": \"web_search_20250305\", \"name\": \"web_search\"}]}",
                  "tools.0", true);
    check_refused("messages, a prefill after a tool use", vitna_convert_messages,
                  "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}, {\"role\": \"assistant\", \"content\": [{\"type\": \"tool_use\", \"id\": \"t\", "
                  "\"name\": \"f\", \"input\": {}}]}], \"tools\": [{\"name\": \"f\", \"input_schema\": {}}]}",
                  "messages", false);
    check_refused("messages, a role of developer", vitna_convert_messages, "{\"messages\": [{\"role\": \"developer\", \"content\": \"x\"}]}", "messages.0",
                  false);
    /* Claude Code's mid-conversation system message: where it stands, ending the user turn before it. */
    check_convert("messages, a system message among them", vitna_convert_messages,
                  "{\"system\": \"S\", \"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"a\"}]}, {\"role\": \"system\", "
                  "\"content\": [{\"type\": \"text\", \"text\": \"Reminder.\", \"cache_control\": {\"type\": \"ephemeral\"}}]}, {\"role\": \"user\", "
                  "\"content\": \"b\"}], \"thinking\": {\"type\": \"adaptive\", \"display\": \"omitted\"}}",
                  "[{\"role\": \"system\", \"content\": \"S\"}, {\"role\": \"user\", \"content\": \"a\"}, {\"role\": \"system\", \"content\": \"Reminder.\"}, "
                  "{\"role\": \"user\", \"content\": \"b\"}]",
                  "", VITNA_TOOLS_AUTO, 1, false);
    check_refused("responses, an item reference", vitna_convert_responses, "{\"input\": [{\"type\": \"item_reference\", \"id\": \"msg_1\"}]}", "input[0]", true);
    check_refused("responses, a tool the client runs through items of its own", vitna_convert_responses,
                  "{\"input\": \"x\", \"tools\": [{\"type\": \"local_shell\"}]}", "tools[0]", true);
    check_refused("responses, no input", vitna_convert_responses, "{\"instructions\": \"x\"}", "input", false);
}

/* --- JSON --- */

static void test_json(void) {
    const char* text = "\xEF\xBB\xBF {\"a\": [1, -2.5e2, true, false, null], \"s\": \"x\\u00e9\\ud83d\\ude80\\ud800q\\n\\\"\", \"o\": {}}";
    char err[160];
    vitna_json_doc_t* doc = vitna_json_parse(text, strlen(text), err, sizeof(err));
    CHECK(doc != NULL, "a valid document parses: %s", err);
    if (doc) {
        const vitna_json_value_t* root = vitna_json_root(doc);
        const vitna_json_value_t* a = vitna_json_get(root, "a");
        double d = 0;
        CHECK(a && a->type == VITNA_JSON_ARRAY && a->u.array.count == 5, "array of five");
        CHECK(a && vitna_json_as_number(a->u.array.items[1], &d) && d == -250.0, "-2.5e2 reads as -250");
        CHECK(a && a->u.array.items[2]->type == VITNA_JSON_TRUE && a->u.array.items[4]->type == VITNA_JSON_NULL, "literals");
        const char* s = vitna_json_as_string(vitna_json_get(root, "s"));
        /* x, e-acute, rocket (a surrogate pair), a lone surrogate as U+FFFD, q, newline, quote */
        const char want[] = "x\xC3\xA9\xF0\x9F\x9A\x80\xEF\xBF\xBDq\n\"";
        CHECK(s && strcmp(s, want) == 0, "escapes decode to UTF-8");
        CHECK(vitna_json_get(root, "o") && vitna_json_get(root, "o")->type == VITNA_JSON_OBJECT, "empty object");
        CHECK(vitna_json_get(root, "missing") == NULL, "a missing key is NULL");
        vitna_json_free(doc);
    }
    const char* bad[] = { "{\"a\":1,}", "[1,2", "\"abc", "{\"a\" 1}", "01", "[1] 2", "\"\x01\"", "tru" };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        vitna_json_doc_t* d = vitna_json_parse(bad[i], strlen(bad[i]), err, sizeof(err));
        CHECK(d == NULL, "invalid JSON is refused: %s", bad[i]);
        vitna_json_free(d);
    }
    /* Nesting past the limit is refused rather than overflowing the stack. */
    size_t depth = VITNA_JSON_MAX_DEPTH + 10;
    char* deep = (char*)malloc(2 * depth + 1);
    for (size_t i = 0; i < depth; i++) { deep[i] = '['; deep[depth + i] = ']'; }
    deep[2 * depth] = '\0';
    vitna_json_doc_t* d = vitna_json_parse(deep, 2 * depth, err, sizeof(err));
    CHECK(d == NULL && strstr(err, "nested") != NULL, "deep nesting is refused");
    vitna_json_free(d);
    free(deep);
}

/* --- SafeTensors --- */

static size_t build_safetensors(unsigned char* buf, const char* header, const void* data, size_t data_len) {
    uint64_t n = strlen(header);
    for (int i = 0; i < 8; i++) buf[i] = (unsigned char)(n >> (8 * i));
    memcpy(buf + 8, header, n);
    memcpy(buf + 8 + n, data, data_len);
    return 8 + n + data_len;
}

static void test_safetensors(void) {
    const char* path = "vitna-unit-test.safetensors";
    unsigned char buf[1024];
    float data[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    char err[256];
    vitna_safetensors_t st;

    size_t n = build_safetensors(buf,
        "{\"__metadata__\":{\"format\":\"pt\"},\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}", data, 16);
    CHECK(write_file(path, buf, n), "write a test file");
    bool ok = vitna_safetensors_open_ex(path, &st, err, sizeof(err));
    CHECK(ok, "a valid file opens: %s", err);
    if (ok) {
        CHECK(st.tensor_count == 1, "__metadata__ is not counted as a tensor (got %zu)", st.tensor_count);
        const vitna_tensor_desc_t* t = vitna_safetensors_find(&st, "w");
        CHECK(t && t->dtype == VITNA_DTYPE_F32 && t->ndim == 2 && vitna_tensor_numel(t) == 4, "the tensor's directory entry");
        CHECK(t && ((const float*)t->data_ptr)[3] == 4.0f, "the tensor's data, in place");
        CHECK(vitna_safetensors_find(&st, "__metadata__") == NULL, "no tensor named __metadata__");
        vitna_safetensors_close(&st);
    }

    struct { const char* header; size_t data_len; const char* why; } bad[] = {
        { "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,32]}}", 16, "outside the data section" },
        { "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,8]}}", 16, "does not match" },
        { "{\"w\":{\"dtype\":\"Q7\",\"shape\":[4],\"data_offsets\":[0,16]}}", 16, "unknown dtype" },
        { "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[8,0]}}", 16, "outside the data section" },
        { "{\"w\":{\"dtype\":\"F32\",\"shape\":[-4],\"data_offsets\":[0,16]}}", 16, "bad shape" },
        { "[1,2]", 0, "not a JSON object" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        n = build_safetensors(buf, bad[i].header, data, bad[i].data_len);
        write_file(path, buf, n);
        ok = vitna_safetensors_open_ex(path, &st, err, sizeof(err));
        CHECK(!ok && strstr(err, bad[i].why) != NULL, "refused (%s): got \"%s\"", bad[i].why, ok ? "opened" : err);
        if (ok) vitna_safetensors_close(&st);
    }
    /* A header length past the end of the file. */
    unsigned char short_file[12] = { 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, '{', '}', 0, 0 };
    write_file(path, short_file, sizeof(short_file));
    ok = vitna_safetensors_open_ex(path, &st, err, sizeof(err));
    CHECK(!ok, "a header length larger than the file is refused");
    if (ok) vitna_safetensors_close(&st);
    remove(path);
}

/* --- Unicode --- */

static void test_unicode(void) {
    CHECK(vitna_uni_is_letter('a') && vitna_uni_is_letter(0x00E9) && vitna_uni_is_letter(0x6771) && vitna_uni_is_letter(0x05E9), "letters");
    CHECK(!vitna_uni_is_letter('1') && !vitna_uni_is_letter(' ') && !vitna_uni_is_letter(0x1F680), "not letters");
    CHECK(vitna_uni_is_number('7') && vitna_uni_is_number(0x0663) && vitna_uni_is_number(0x216B) && vitna_uni_is_number(0x00BD), "numbers: Nd, Nl, No");
    CHECK(!vitna_uni_is_number('x'), "not a number");
    CHECK(vitna_uni_is_space(' ') && vitna_uni_is_space('\t') && vitna_uni_is_space(0x3000) && vitna_uni_is_space(0x85), "White_Space");
    CHECK(!vitna_uni_is_space(0x1D) && !vitna_uni_is_space(0x200B), "U+001D and U+200B are not White_Space");
    uint32_t cp;
    const unsigned char rocket[] = { 0xF0, 0x9F, 0x9A, 0x80 };
    CHECK(vitna_utf8_decode(rocket, 4, &cp) == 4 && cp == 0x1F680, "a four-byte sequence");
    const unsigned char overlong[] = { 0xC0, 0xAF };
    CHECK(vitna_utf8_decode(overlong, 2, &cp) == 1 && cp >= 0x110000, "an overlong sequence is one invalid byte");
    const unsigned char surrogate[] = { 0xED, 0xA0, 0x80 };
    CHECK(vitna_utf8_decode(surrogate, 3, &cp) == 1 && cp >= 0x110000, "an encoded surrogate is invalid");
}

static size_t put_utf8(uint32_t cp, unsigned char* out) {
    if (cp < 0x80) { out[0] = (unsigned char)cp; return 1; }
    if (cp < 0x800) { out[0] = (unsigned char)(0xC0 | (cp >> 6)); out[1] = (unsigned char)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) {
        out[0] = (unsigned char)(0xE0 | (cp >> 12));
        out[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (unsigned char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (unsigned char)(0xF0 | (cp >> 18));
    out[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (unsigned char)(0x80 | (cp & 0x3F));
    return 4;
}

/* One case for each part of NFC, the expected forms from Python 3.12's
 * unicodedata.normalize, which has the Unicode version of the engine's
 * tables. engine/tools/check_nfc.py compares every code point, and a million
 * random strings of marks, composites and jamo, the same way. */
static void test_nfc(void) {
    static const struct {
        uint32_t in[4];
        uint32_t out[4];
        const char* what;
    } cases[] = {
        { { 0x65, 0x301 }, { 0xE9 }, "a mark composes with its starter" },
        { { 0x212B }, { 0xC5 }, "a singleton decomposes, and stays decomposed" },
        { { 0x1100, 0x1161, 0x11A8 }, { 0xAC01 }, "Hangul jamo compose into a syllable" },
        { { 0xAC00, 0x11A8 }, { 0xAC01 }, "a syllable takes a trailing consonant" },
        { { 0x958 }, { 0x915, 0x93C }, "a composition exclusion stays decomposed" },
        { { 0x344 }, { 0x308, 0x301 }, "a decomposition starting with a mark stays decomposed" },
        { { 0x65, 0x302, 0x323 }, { 0x1EC7 }, "marks reorder by class, then compose" },
        { { 0x3C9, 0x300, 0xE4B }, { 0x1F7C, 0xE4B }, "a mark composes past a mark of a lower class it moved behind" },
        { { 0x61, 0x300, 0x300 }, { 0xE0, 0x300 }, "a second mark of the same class is blocked" },
        { { 0xB47, 0xB3E }, { 0xB4B }, "two starters compose" },
        { { 0xFB01 }, { 0xFB01 }, "a compatibility ligature is left alone" },
        { { 0x301, 0x65 }, { 0x301, 0x65 }, "a leading mark has no starter to join" },
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        unsigned char in[16], want[16];
        size_t n_in = 0, n_want = 0;
        for (size_t i = 0; i < 4 && cases[c].in[i]; i++) n_in += put_utf8(cases[c].in[i], in + n_in);
        for (size_t i = 0; i < 4 && cases[c].out[i]; i++) n_want += put_utf8(cases[c].out[i], want + n_want);
        size_t n = 0;
        unsigned char* got = vitna_uni_nfc(in, n_in, &n);
        CHECK(got && n == n_want && memcmp(got, want, n) == 0, "NFC: %s", cases[c].what);
        free(got);
    }
    /* A byte that is not UTF-8 passes through as a starter that composes with nothing. */
    const unsigned char odd[] = { 'e', 0xFF, 0xCC, 0x81 };
    size_t n = 0;
    unsigned char* got = vitna_uni_nfc(odd, sizeof(odd), &n);
    CHECK(got && n == sizeof(odd) && memcmp(got, odd, n) == 0, "NFC: an invalid byte stays, and blocks composition across it");
    free(got);
    CHECK(vitna_uni_combining_class(0x301) == 230 && vitna_uni_combining_class(0x323) == 220 && vitna_uni_combining_class('a') == 0, "combining classes");
}

/* --- Tokenizer, on a vocabulary small enough to work by hand --- */

static const char* TINY_TOKENIZER =
    "{\"version\":\"1.0\",\"added_tokens\":[{\"id\":11,\"content\":\"<s>\",\"single_word\":false,\"lstrip\":false,"
    "\"rstrip\":false,\"normalized\":false,\"special\":true}],\"normalizer\":null,"
    "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Digits\",\"individual_digits\":true},"
    "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":true}]},"
    "\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\"},"
    "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,"
    "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,"
    "\"vocab\":{\"a\":0,\"b\":1,\"c\":2,\"d\":3,\"\\u0120\":4,\"1\":5,\"2\":6,\"ab\":7,\"bc\":8,\"abc\":9,"
    "\"\\u0120a\":10,\"<s>\":11,\"aa\":12,\"!\":13,\"?\":14,\"!?\":15},"
    "\"merges\":[\"a b\",\"b c\",\"ab c\",\"\\u0120 a\",\"a a\",\"! ?\"]}}";

static bool ids_equal(const vitna_token_list_t* got, const int32_t* want, size_t n) {
    if (got->count != n) return false;
    for (size_t i = 0; i < n; i++) if (got->ids[i] != want[i]) return false;
    return true;
}

static void test_tokenizer(void) {
    const char* path = "vitna-unit-test-tokenizer.json";
    write_file(path, TINY_TOKENIZER, strlen(TINY_TOKENIZER));
    char err[256];
    vitna_tokenizer_t* tok = vitna_tokenizer_load(path, err, sizeof(err));
    CHECK(tok != NULL, "the tiny tokenizer loads: %s", err);
    if (tok) {
        struct { const char* text; int32_t ids[8]; size_t n; const char* why; } cases[] = {
            { "abc", { 9 }, 1, "merges apply lowest rank first: a+b, then ab+c" },
            { "bc", { 8 }, 1, "a single merge" },
            { "abab", { 7, 7 }, 2, "a merge applies at every position" },
            { "aaa", { 12, 0 }, 2, "equal ranks merge leftmost first" },
            { "a\x04" "b", { 0, 1 }, 2, "a byte with no token is dropped, and pieces do not merge across the split" },
            { "!\x04?", { 15 }, 1, "inside one piece, the neighbours of a dropped byte merge" },
            { "a12", { 0, 5, 6 }, 3, "each digit is its own piece" },
            { "<s>ab<s>", { 11, 7, 11 }, 3, "added tokens are matched before anything else" },
            { " a", { 10 }, 1, "a single leading space joins the letters" },
            { "  a", { 4, 10 }, 2, "a run of spaces before a letter leaves its last space to it" },
            { "", { 0 }, 0, "nothing in, nothing out" },
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            vitna_token_list_t got = {0};
            vitna_tokenizer_encode(tok, cases[i].text, strlen(cases[i].text), &got);
            CHECK(ids_equal(&got, cases[i].ids, cases[i].n), "%s (%zu ids)", cases[i].why, got.count);
            vitna_token_list_free(&got);
        }
        size_t n = 0;
        const unsigned char* b = vitna_tokenizer_token_bytes(tok, 10, &n);
        CHECK(b && n == 2 && b[0] == ' ' && b[1] == 'a', "a byte-level token decodes to its bytes");
        CHECK(vitna_tokenizer_is_special(tok, 11) && !vitna_tokenizer_is_special(tok, 7), "special tokens");
        vitna_tokenizer_free(tok);
    }
    /* Anything the loader does not implement is refused, not approximated. */
    const char* unsupported = "{\"normalizer\":{\"type\":\"NFKC\"},\"pre_tokenizer\":{\"type\":\"ByteLevel\"},"
                              "\"model\":{\"type\":\"BPE\",\"vocab\":{},\"merges\":[]}}";
    write_file(path, unsupported, strlen(unsupported));
    tok = vitna_tokenizer_load(path, err, sizeof(err));
    CHECK(tok == NULL && strstr(err, "normalizer") != NULL, "a normalizer other than NFC is refused");
    vitna_tokenizer_free(tok);
    const char* adds_bos = "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"post_processor\":{\"type\":\"TemplateProcessing\","
                           "\"single\":[{\"SpecialToken\":{\"id\":\"<s>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}],"
                           "\"special_tokens\":{\"<s>\":{\"id\":\"<s>\",\"ids\":[0],\"tokens\":[\"<s>\"]}}},"
                           "\"model\":{\"type\":\"BPE\",\"vocab\":{},\"merges\":[]}}";
    write_file(path, adds_bos, strlen(adds_bos));
    tok = vitna_tokenizer_load(path, err, sizeof(err));
    CHECK(tok == NULL && strstr(err, "post_processor") != NULL, "a post-processor that adds a token is refused");
    vitna_tokenizer_free(tok);
    remove(path);
}

/* NFC, and added tokens matched as the tokenizers library matches them:
 * those not normalized in the text as written, then those that are, in
 * normalized text, as their own content normalized. Token 16 is written
 * decomposed, e and a combining acute; 17 overlaps the special <s>. The
 * post-processor is a template that adds nothing, as OLMoE's is. */
static const char* TINY_NFC_TOKENIZER =
    "{\"version\":\"1.0\",\"added_tokens\":["
    "{\"id\":11,\"content\":\"<s>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true},"
    "{\"id\":16,\"content\":\"e\\u0301\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":true,\"special\":false},"
    "{\"id\":17,\"content\":\"a<\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":true,\"special\":false}],"
    "\"normalizer\":{\"type\":\"NFC\"},"
    "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":true},"
    "\"post_processor\":{\"type\":\"TemplateProcessing\",\"single\":[{\"Sequence\":{\"id\":\"A\",\"type_id\":0}}],"
    "\"pair\":[{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},{\"Sequence\":{\"id\":\"B\",\"type_id\":1}}],\"special_tokens\":{}},"
    "\"decoder\":{\"type\":\"ByteLevel\"},"
    "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,"
    "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,"
    "\"vocab\":{\"a\":0,\"b\":1,\"<s>\":11},\"merges\":[]}}";

static void test_tokenizer_nfc(void) {
    const char* path = "vitna-unit-test-tokenizer-nfc.json";
    write_file(path, TINY_NFC_TOKENIZER, strlen(TINY_NFC_TOKENIZER));
    char err[256];
    vitna_tokenizer_t* tok = vitna_tokenizer_load(path, err, sizeof(err));
    CHECK(tok != NULL, "the NFC tokenizer loads: %s", err);
    if (tok) {
        struct { const char* text; int32_t ids[4]; size_t n; const char* why; } cases[] = {
            { "\xC3\xA9", { 16 }, 1, "a normalized added token is matched as its content normalized" },
            { "e\xCC\x81", { 16 }, 1, "and in the text normalized" },
            { "a<s>", { 0, 11 }, 2, "a token not normalized is matched first, even where a normalized one starts earlier" },
            { "a<b", { 17, 1 }, 2, "a normalized token is matched where nothing else is" },
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            vitna_token_list_t got = {0};
            vitna_tokenizer_encode(tok, cases[i].text, strlen(cases[i].text), &got);
            CHECK(ids_equal(&got, cases[i].ids, cases[i].n), "%s (%zu ids)", cases[i].why, got.count);
            vitna_token_list_free(&got);
        }
        size_t n = 0;
        unsigned char* norm = vitna_tokenizer_normalize(tok, "e\xCC\x81", 3, &n);
        CHECK(norm && n == 2 && memcmp(norm, "\xC3\xA9", 2) == 0, "the normalizer is NFC");
        free(norm);
        vitna_tokenizer_free(tok);
    }
    remove(path);
}

/* A BERT tokenizer, WordPiece, on a vocabulary small enough to work by hand:
 * BertNormalizer that cleans, spaces CJK, strips accents and lowercases, a
 * word limit of 10 characters, and [CLS] and [SEP] either side. */
static const char* TINY_WORDPIECE =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":["
    "{\"id\":0,\"content\":\"[PAD]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true},"
    "{\"id\":1,\"content\":\"[UNK]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true},"
    "{\"id\":2,\"content\":\"[CLS]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true},"
    "{\"id\":3,\"content\":\"[SEP]\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}],"
    "\"normalizer\":{\"type\":\"BertNormalizer\",\"clean_text\":true,\"handle_chinese_chars\":true,\"strip_accents\":null,\"lowercase\":true},"
    "\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},"
    "\"post_processor\":{\"type\":\"TemplateProcessing\",\"single\":[{\"SpecialToken\":{\"id\":\"[CLS]\",\"type_id\":0}},"
    "{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},{\"SpecialToken\":{\"id\":\"[SEP]\",\"type_id\":0}}],"
    "\"special_tokens\":{\"[CLS]\":{\"id\":\"[CLS]\",\"ids\":[2],\"tokens\":[\"[CLS]\"]},\"[SEP]\":{\"id\":\"[SEP]\",\"ids\":[3],\"tokens\":[\"[SEP]\"]}}},"
    "\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":true},"
    "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"[UNK]\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":10,"
    "\"vocab\":{\"[PAD]\":0,\"[UNK]\":1,\"[CLS]\":2,\"[SEP]\":3,\"un\":4,\"##aff\":5,\"##able\":6,\"a\":7,\"##b\":8,\"cafe\":9,"
    "\",\":10,\"\\u4e2d\":11,\"!\":12,\"hello\":13,\"##s\":14,\"\\u03c3\":15,\"ab\":16}}}";

static void test_wordpiece(void) {
    const char* path = "vitna-unit-test-wordpiece.json";
    write_file(path, TINY_WORDPIECE, strlen(TINY_WORDPIECE));
    char err[256];
    vitna_tokenizer_t* tok = vitna_tokenizer_load(path, err, sizeof(err));
    CHECK(tok != NULL && vitna_tokenizer_is_wordpiece(tok), "the tiny WordPiece tokenizer loads: %s", err);
    if (tok) {
        struct { const char* text; int32_t ids[10]; size_t n; const char* why; } cases[] = {
            { "unaffable", { 2, 4, 5, 6, 3 }, 5, "the longest entries left to right, each after the first with ##" },
            { "UNAFFABLE", { 2, 4, 5, 6, 3 }, 5, "lowercased" },
            { "unaffableable", { 2, 1, 3 }, 3, "a word over the 10-character limit is the unknown token" },
            { "Caf\xC3\xA9, hellos!", { 2, 9, 10, 13, 14, 12, 3 }, 7, "accents stripped, and punctuation split off as words of its own" },
            { "a\xE4\xB8\xAD" "b", { 2, 7, 11, 1, 3 }, 5, "a CJK ideograph is a word, so b stands alone, where it is not spelled" },
            { "ab", { 2, 16, 3 }, 3, "the whole word where the vocabulary has it, not a then ##b" },
            { "abb", { 2, 16, 8, 3 }, 4, "ab, then ##b" },
            { "ac", { 2, 1, 3 }, 3, "a word with a part nothing spells is the unknown token, whole" },
            { "x[SEP]a", { 2, 1, 3, 7, 3 }, 5, "an added token is matched as written" },
            { "[sep]", { 2, 1, 1, 1, 3 }, 5, "and only as written: lowercase it is brackets around a word" },
            { "a\x07" "b\x0B" "b", { 2, 16, 8, 3 }, 4, "BEL and vertical tab are dropped, not made spaces, so the word stays whole" },
            { "a\tb", { 2, 7, 1, 3 }, 4, "a tab is a space" },
            { "\xCE\xA3", { 2, 15, 3 }, 3, "capital sigma lowercases to sigma, character by character" },
            { "", { 2, 3 }, 2, "an empty text is [CLS] and [SEP]" },
            { "a\xC3", { 2, 1, 3 }, 3, "a byte that is not UTF-8 stays in its word" },
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            vitna_token_list_t got = {0};
            vitna_tokenizer_encode(tok, cases[i].text, strlen(cases[i].text), &got);
            CHECK(ids_equal(&got, cases[i].ids, cases[i].n), "%s (%zu ids)", cases[i].why, got.count);
            vitna_token_list_free(&got);
        }
        size_t n = 0;
        unsigned char* norm = vitna_tokenizer_normalize(tok, "Ab\x07 \xC3\xA9\xE4\xB8\xAD", 9, &n);
        const char want[] = "ab e \xE4\xB8\xAD ";
        CHECK(norm && n == sizeof(want) - 1 && memcmp(norm, want, n) == 0, "the normalizer: cleaned, CJK spaced, accents stripped, lowercased");
        free(norm);
        const unsigned char* b = vitna_tokenizer_token_bytes(tok, 13, &n);
        CHECK(b && n == 5 && memcmp(b, "hello", 5) == 0, "a token's text");
        CHECK(vitna_tokenizer_is_special(tok, 2) && !vitna_tokenizer_is_special(tok, 7), "special tokens");
        CHECK(vitna_tokenizer_vocab_size(tok) == 17, "the vocabulary size");
        /* Pair encoding: [CLS] A [SEP] B [SEP] with segment type ids 0 then 1. */
        {
            vitna_token_list_t pids = {0}, ptids = {0};
            const int32_t want_ids[] = { 2, 13, 3, 9, 12, 3 };
            const int32_t want_tids[] = { 0, 0, 0, 1, 1, 1 };
            CHECK(vitna_tokenizer_encode_pair(tok, "hello", 5, "cafe!", 5, &pids, &ptids), "wordpiece pair encoding succeeds");
            CHECK(ids_equal(&pids, want_ids, 6), "wordpiece pair ids match [CLS] A [SEP] B [SEP]");
            CHECK(ids_equal(&ptids, want_tids, 6), "wordpiece pair type_ids are 0 for A and 1 for B");
            vitna_token_list_free(&pids);
            vitna_token_list_free(&ptids);
        }
        vitna_tokenizer_free(tok);
    }
    /* What it does not implement is refused, not approximated. */
    const struct { const char* json; const char* why; } refused[] = {
        { "{\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},"
          "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"u\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":9,\"vocab\":{\"u\":0}}}",
          "BertNormalizer" },
        { "{\"pre_tokenizer\":{\"type\":\"Whitespace\"},"
          "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"u\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":9,\"vocab\":{\"u\":0}}}",
          "BertPreTokenizer" },
        { "{\"truncation\":{\"max_length\":8},\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},"
          "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"u\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":9,\"vocab\":{\"u\":0}}}",
          "truncation" },
        { "{\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},\"added_tokens\":[{\"id\":1,\"content\":\"x\",\"normalized\":true}],"
          "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"u\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":9,\"vocab\":{\"u\":0}}}",
          "added token" },
        { "{\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},"
          "\"model\":{\"type\":\"WordPiece\",\"unk_token\":\"missing\",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":9,\"vocab\":{\"u\":0}}}",
          "unk_token" },
    };
    for (size_t i = 0; i < sizeof(refused) / sizeof(refused[0]); i++) {
        write_file(path, refused[i].json, strlen(refused[i].json));
        tok = vitna_tokenizer_load(path, err, sizeof(err));
        CHECK(tok == NULL && strstr(err, refused[i].why) != NULL, "refused (%s): got \"%s\"", refused[i].why, tok ? "loaded" : err);
        vitna_tokenizer_free(tok);
    }
    remove(path);
}

/* A minimal SentencePiece Unigram tokenizer with Strip, Replace(" {2,}"),
 * Metaspace, Viterbi DP, and single/pair TemplateProcessing. */
static const char* TINY_UNIGRAM =
    "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":["
    "{\"id\":0,\"content\":\"<s>\",\"special\":true,\"normalized\":false},"
    "{\"id\":1,\"content\":\"<pad>\",\"special\":true,\"normalized\":false},"
    "{\"id\":2,\"content\":\"</s>\",\"special\":true,\"normalized\":false},"
    "{\"id\":3,\"content\":\"<unk>\",\"special\":true,\"normalized\":false}],"
    "\"normalizer\":{\"type\":\"Sequence\",\"normalizers\":["
    "{\"type\":\"Strip\",\"strip_left\":false,\"strip_right\":true},"
    "{\"type\":\"Replace\",\"pattern\":{\"Regex\":\" {2,}\"},\"content\":\"\\u2581\"}]},"
    "\"pre_tokenizer\":{\"type\":\"Metaspace\",\"replacement\":\"\\u2581\",\"add_prefix_space\":true,\"prepend_scheme\":\"always\"},"
    "\"post_processor\":{\"type\":\"TemplateProcessing\","
    "\"single\":[{\"SpecialToken\":{\"id\":\"<s>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},{\"SpecialToken\":{\"id\":\"</s>\",\"type_id\":0}}],"
    "\"pair\":[{\"SpecialToken\":{\"id\":\"<s>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},{\"SpecialToken\":{\"id\":\"</s>\",\"type_id\":0}},"
    "{\"SpecialToken\":{\"id\":\"</s>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"B\",\"type_id\":0}},{\"SpecialToken\":{\"id\":\"</s>\",\"type_id\":0}}],"
    "\"special_tokens\":{\"<s>\":{\"id\":\"<s>\",\"ids\":[0],\"tokens\":[\"<s>\"]},\"</s>\":{\"id\":\"</s>\",\"ids\":[2],\"tokens\":[\"</s>\"]}}},"
    "\"model\":{\"type\":\"Unigram\",\"unk_id\":3,\"vocab\":["
    "[\"<s>\",0.0],[\"<pad>\",0.0],[\"</s>\",0.0],[\"<unk>\",0.0],"
    "[\"\\u2581hello\",-1.0],[\"\\u2581world\",-1.5],[\"\\u2581he\",-2.0],[\"llo\",-2.0],"
    "[\"\\u2581\",-3.0],[\"a\",-2.5],[\"b\",-2.5],[\"ab\",-1.0]]}}";

static void test_unigram(void) {
    const char* path = "vitna-unit-test-unigram.json";
    write_file(path, TINY_UNIGRAM, strlen(TINY_UNIGRAM));
    char err[256];
    vitna_tokenizer_t* tok = vitna_tokenizer_load(path, err, sizeof(err));
    CHECK(tok != NULL && vitna_tokenizer_is_unigram(tok), "tiny Unigram tokenizer loads: %s", err);
    if (tok) {
        vitna_token_list_t ids = {0}, tids = {0};
        const int32_t want1[] = { 0, 4, 5, 2 }; /* <s> ▁hello ▁world </s> */
        CHECK(vitna_tokenizer_encode(tok, "hello   world  ", 15, &ids), "unigram single encode");
        CHECK(ids_equal(&ids, want1, 4), "unigram chooses higher-scoring whole piece and collapses/strips spaces");
        vitna_token_list_free(&ids);

        /* Unknown characters fuse to a single <unk> (id=3). */
        const int32_t want_unk[] = { 0, 8, 3, 2 }; /* <s> ▁ <unk> </s> */
        CHECK(vitna_tokenizer_encode(tok, "xyz", 3, &ids), "unigram unk encode");
        CHECK(ids_equal(&ids, want_unk, 4), "unigram fuses consecutive unknown codepoints");
        vitna_token_list_free(&ids);

        /* Pair template: <s> A </s> </s> B </s> */
        const int32_t want_pair[] = { 0, 4, 2, 2, 5, 2 };
        const int32_t want_tids[] = { 0, 0, 0, 0, 0, 0 };
        CHECK(vitna_tokenizer_encode_pair(tok, "hello", 5, "world", 5, &ids, &tids), "unigram pair encode");
        CHECK(ids_equal(&ids, want_pair, 6), "unigram pair uses XLM-R <s> A </s> </s> B </s>");
        CHECK(ids_equal(&tids, want_tids, 6), "unigram pair type_ids are all 0");
        vitna_token_list_free(&ids);
        vitna_token_list_free(&tids);
        vitna_tokenizer_free(tok);
    }
    remove(path);
}

/* --- Float operations --- */

static void test_conversions(void) {
    CHECK(vitna_bf16_to_f32(0x3F80) == 1.0f && vitna_bf16_to_f32(0xC000) == -2.0f, "bf16");
    CHECK(vitna_f16_to_f32(0x3C00) == 1.0f && vitna_f16_to_f32(0xC000) == -2.0f, "f16 normal");
    CHECK(vitna_f16_to_f32(0x0001) == ldexpf(1.0f, -24), "f16 smallest subnormal");
    CHECK(vitna_f16_to_f32(0x03FF) == ldexpf(1023.0f, -24), "f16 largest subnormal");
    CHECK(vitna_f16_to_f32(0x7BFF) == 65504.0f && isinf(vitna_f16_to_f32(0x7C00)) && isnan(vitna_f16_to_f32(0x7E00)), "f16 max, inf, nan");
}

static double rel_err(double got, double want, double scale) {
    return fabs(got - want) / (scale > 1e-30 ? scale : 1e-30);
}

static void test_matvec(void) {
    const size_t shapes[][2] = { { 3, 5 }, { 67, 131 }, { 64, 576 }, { 17, 1536 } };
    for (size_t s = 0; s < 4; s++) {
        size_t rows = shapes[s][0], cols = shapes[s][1];
        uint16_t* wb = (uint16_t*)malloc(rows * cols * sizeof(uint16_t));
        float* wf = (float*)malloc(rows * cols * sizeof(float));
        float* x = (float*)malloc(cols * sizeof(float));
        float* y = (float*)malloc(rows * sizeof(float));
        float* ys = (float*)malloc(rows * sizeof(float));
        for (size_t i = 0; i < rows * cols; i++) {
            float v = rnd_f(-1.0f, 1.0f);
            uint32_t bits;
            memcpy(&bits, &v, 4);
            wb[i] = (uint16_t)(bits >> 16);
            wf[i] = vitna_bf16_to_f32(wb[i]);
        }
        for (size_t c = 0; c < cols; c++) x[c] = rnd_f(-2.0f, 2.0f);
        double worst_b = 0, worst_f = 0, worst_s = 0;
        vitna_matvec(wb, VITNA_DTYPE_BF16, x, y, rows, cols);
        vitna_matvec_scalar(wb, VITNA_DTYPE_BF16, x, ys, rows, cols);
        for (size_t r = 0; r < rows; r++) {
            double ref = 0, mag = 0;
            for (size_t c = 0; c < cols; c++) {
                ref += (double)wf[r * cols + c] * x[c];
                mag += fabs((double)wf[r * cols + c] * x[c]);
            }
            double e1 = rel_err(y[r], ref, mag), e2 = rel_err(ys[r], ref, mag);
            if (e1 > worst_b) worst_b = e1;
            if (e2 > worst_s) worst_s = e2;
        }
        vitna_matvec(wf, VITNA_DTYPE_F32, x, y, rows, cols);
        for (size_t r = 0; r < rows; r++) {
            double ref = 0, mag = 0;
            for (size_t c = 0; c < cols; c++) {
                ref += (double)wf[r * cols + c] * x[c];
                mag += fabs((double)wf[r * cols + c] * x[c]);
            }
            double e = rel_err(y[r], ref, mag);
            if (e > worst_f) worst_f = e;
        }
        /* float32 accumulation of up to 1536 products: within a few 1e-6 of
         * the double-precision sum, relative to the sum of magnitudes. */
        CHECK(worst_b < 2e-5 && worst_s < 2e-5 && worst_f < 2e-5,
              "matvec %zux%zu (%s path): bf16 %.2e, scalar %.2e, f32 %.2e", rows, cols, vitna_matvec_path(), worst_b, worst_s, worst_f);
        free(wb); free(wf); free(x); free(y); free(ys);
    }
}

static uint8_t* random_matrix(vitna_dtype_t dt, size_t rows, size_t cols);

static void test_matvec_pool(void) {
    const vitna_dtype_t dtypes[] = {
        VITNA_DTYPE_F32, VITNA_DTYPE_BF16, VITNA_DTYPE_F16,
        VITNA_DTYPE_Q8_0, VITNA_DTYPE_Q2_K, VITNA_DTYPE_Q3_K,
        VITNA_DTYPE_Q4_K, VITNA_DTYPE_Q5_K, VITNA_DTYPE_Q6_K,
    };
    const size_t shapes[][2] = { { 131, 256 }, { 256, 512 } };
    const size_t thread_counts[] = { 1, 2, 4, 8 };

    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        const size_t rows = shapes[s][0], cols = shapes[s][1];
        float* x = (float*)malloc(cols * sizeof(float));
        float* ref = (float*)malloc(rows * sizeof(float));
        float* got = (float*)malloc(rows * sizeof(float));
        for (size_t c = 0; c < cols; c++) x[c] = rnd_f(-2.0f, 2.0f);

        for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); d++) {
            const vitna_dtype_t dt = dtypes[d];
            uint8_t* w = random_matrix(dt, rows, cols);
            CHECK(w != NULL, "alloc %s %zux%zu", vitna_dtype_name(dt), rows, cols);
            if (!w) continue;
            vitna_matvec(w, dt, x, ref, rows, cols);
            bool all_exact = true;
            for (size_t tc = 0; tc < sizeof(thread_counts) / sizeof(thread_counts[0]); tc++) {
                vitna_pool_t* pool = vitna_pool_create(thread_counts[tc]);
                memset(got, 0xFF, rows * sizeof(float));
                vitna_matvec_pool(pool, w, dt, x, got, rows, cols);
                if (memcmp(got, ref, rows * sizeof(float)) != 0) all_exact = false;
                vitna_pool_free(pool);
            }
            CHECK(all_exact, "vitna_matvec_pool %s %zux%zu is bit-exact on 1, 2, 4, 8 threads", vitna_dtype_name(dt), rows, cols);
            free(w);
        }
        free(x);
        free(ref);
        free(got);
    }

    /* Mixed-dtype shared-input projection (Q=Q4_K, K=Q4_K, V=Q6_K as in GGUF Q4_K_M). */
    {
        const size_t cols = 512, rq = 256, rk = 128, rv = 128;
        uint8_t* wq = random_matrix(VITNA_DTYPE_Q4_K, rq, cols);
        uint8_t* wk = random_matrix(VITNA_DTYPE_Q4_K, rk, cols);
        uint8_t* wv = random_matrix(VITNA_DTYPE_Q6_K, rv, cols);
        float* x = (float*)malloc(cols * sizeof(float));
        float* ref_q = (float*)malloc(rq * sizeof(float));
        float* ref_k = (float*)malloc(rk * sizeof(float));
        float* ref_v = (float*)malloc(rv * sizeof(float));
        float* got_q = (float*)malloc(rq * sizeof(float));
        float* got_k = (float*)malloc(rk * sizeof(float));
        float* got_v = (float*)malloc(rv * sizeof(float));
        for (size_t c = 0; c < cols; c++) x[c] = rnd_f(-2.0f, 2.0f);
        vitna_matvec(wq, VITNA_DTYPE_Q4_K, x, ref_q, rq, cols);
        vitna_matvec(wk, VITNA_DTYPE_Q4_K, x, ref_k, rk, cols);
        vitna_matvec(wv, VITNA_DTYPE_Q6_K, x, ref_v, rv, cols);
        const vitna_matvec_out_t outs[3] = {
            { wq, VITNA_DTYPE_Q4_K, got_q, rq },
            { wk, VITNA_DTYPE_Q4_K, got_k, rk },
            { wv, VITNA_DTYPE_Q6_K, got_v, rv },
        };
        bool multi_exact = true;
        for (size_t tc = 0; tc < sizeof(thread_counts) / sizeof(thread_counts[0]); tc++) {
            vitna_pool_t* pool = vitna_pool_create(thread_counts[tc]);
            memset(got_q, 0xFF, rq * sizeof(float));
            memset(got_k, 0xFF, rk * sizeof(float));
            memset(got_v, 0xFF, rv * sizeof(float));
            vitna_matvec_multi_pool(pool, outs, 3, x, cols);
            if (memcmp(got_q, ref_q, rq * sizeof(float)) != 0 ||
                memcmp(got_k, ref_k, rk * sizeof(float)) != 0 ||
                memcmp(got_v, ref_v, rv * sizeof(float)) != 0) {
                multi_exact = false;
            }
            vitna_pool_free(pool);
        }
        CHECK(multi_exact, "vitna_matvec_multi_pool mixed Q4_K/Q6_K is bit-exact on 1, 2, 4, 8 threads");
        free(wq); free(wk); free(wv);
        free(x); free(ref_q); free(ref_k); free(ref_v);
        free(got_q); free(got_k); free(got_v);
    }
}

static void test_matvec_fast(void) {
    const vitna_dtype_t dtypes[] = {
        VITNA_DTYPE_Q4_K, VITNA_DTYPE_Q5_K, VITNA_DTYPE_Q6_K, VITNA_DTYPE_Q8_0
    };
    const size_t thread_counts[] = { 1, 2, 4, 8 };
    const size_t rows = 131, cols = 512;
    float* x = (float*)malloc(cols * sizeof(float));
    float* exact = (float*)malloc(rows * sizeof(float));
    float* fast1 = (float*)malloc(rows * sizeof(float));
    float* got = (float*)malloc(rows * sizeof(float));
    for (size_t c = 0; c < cols; c++) x[c] = rnd_f(-2.0f, 2.0f);

    for (size_t d = 0; d < sizeof(dtypes) / sizeof(dtypes[0]); d++) {
        const vitna_dtype_t dt = dtypes[d];
        uint8_t* w = random_matrix(dt, rows, cols);
        vitna_matvec(w, dt, x, exact, rows, cols);
        vitna_matvec_fast(w, dt, x, fast1, rows, cols);
        double max_err = 0.0, max_ref = 1e-6;
        for (size_t r = 0; r < rows; r++) {
            const double e = fabs((double)fast1[r] - (double)exact[r]);
            if (e > max_err) max_err = e;
            if (fabs((double)exact[r]) > max_ref) max_ref = fabs((double)exact[r]);
        }
        const double rel = max_err / max_ref;
        CHECK(rel < 0.02, "vitna_matvec_fast %s %zux%zu close to exact (rel %.4f)", vitna_dtype_name(dt), rows, cols, rel);

        bool all_exact = true;
        for (size_t tc = 0; tc < sizeof(thread_counts) / sizeof(thread_counts[0]); tc++) {
            vitna_pool_t* pool = vitna_pool_create(thread_counts[tc]);
            memset(got, 0xFF, rows * sizeof(float));
            vitna_matvec_pool_fast(pool, w, dt, x, got, rows, cols);
            if (memcmp(got, fast1, rows * sizeof(float)) != 0) all_exact = false;
            vitna_pool_free(pool);
        }
        CHECK(all_exact, "vitna_matvec_pool_fast %s %zux%zu is bit-identical on 1, 2, 4, 8 threads", vitna_dtype_name(dt), rows, cols);
        free(w);
    }

    /* Mixed-dtype multi-output fast pool matches single-threaded fast matvec bit-for-bit. */
    {
        const size_t rq = 128, rk = 64, rv = 64;
        uint8_t* wq = random_matrix(VITNA_DTYPE_Q4_K, rq, cols);
        uint8_t* wk = random_matrix(VITNA_DTYPE_Q8_0, rk, cols);
        uint8_t* wv = random_matrix(VITNA_DTYPE_Q6_K, rv, cols);
        float* fq = (float*)malloc(rq * sizeof(float));
        float* fk = (float*)malloc(rk * sizeof(float));
        float* fv = (float*)malloc(rv * sizeof(float));
        float* gq = (float*)malloc(rq * sizeof(float));
        float* gk = (float*)malloc(rk * sizeof(float));
        float* gv = (float*)malloc(rv * sizeof(float));
        vitna_matvec_fast(wq, VITNA_DTYPE_Q4_K, x, fq, rq, cols);
        vitna_matvec_fast(wk, VITNA_DTYPE_Q8_0, x, fk, rk, cols);
        vitna_matvec_fast(wv, VITNA_DTYPE_Q6_K, x, fv, rv, cols);
        const vitna_matvec_out_t outs[3] = {
            { wq, VITNA_DTYPE_Q4_K, gq, rq },
            { wk, VITNA_DTYPE_Q8_0, gk, rk },
            { wv, VITNA_DTYPE_Q6_K, gv, rv },
        };
        vitna_pool_t* pool = vitna_pool_create(4);
        vitna_matvec_multi_pool_fast(pool, outs, 3, x, cols);
        vitna_pool_free(pool);
        CHECK(memcmp(gq, fq, rq * sizeof(float)) == 0 &&
              memcmp(gk, fk, rk * sizeof(float)) == 0 &&
              memcmp(gv, fv, rv * sizeof(float)) == 0,
              "vitna_matvec_multi_pool_fast mixed Q4_K/Q8_0/Q6_K matches single-thread bit-for-bit");
        free(wq); free(wk); free(wv);
        free(fq); free(fk); free(fv);
        free(gq); free(gk); free(gv);
    }
    free(x); free(exact); free(fast1); free(got);
}

static void test_route_softmax_exact(void) {
    float logits[64];
    for (int i = 0; i < 64; i++) logits[i] = rnd_f(-4.0f, 4.0f);
    const int32_t order[8] = { 2, 7, 15, 23, 31, 40, 51, 60 };
    float w_raw[8], w_norm[8], w_repeat[8];
    vitna_route_softmax_exact(logits, 64, order, 8, false, w_raw);
    vitna_route_softmax_exact(logits, 64, order, 8, false, w_repeat);
    CHECK(memcmp(w_raw, w_repeat, sizeof(w_raw)) == 0, "vitna_route_softmax_exact is repeatable bit for bit");

    double mx = logits[0];
    for (int i = 1; i < 64; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0.0;
    for (int i = 0; i < 64; i++) sum += exp((double)logits[i] - mx);
    double worst_raw = 0.0, top_sum = 0.0;
    for (int k = 0; k < 8; k++) {
        const double ref = exp((double)logits[order[k]] - mx) / sum;
        const double diff = fabs((double)w_raw[k] - ref);
        if (diff > worst_raw) worst_raw = diff;
        top_sum += ref;
    }
    CHECK(worst_raw < 1e-6, "vitna_route_softmax_exact raw matches double softmax (worst %.2e)", worst_raw);

    vitna_route_softmax_exact(logits, 64, order, 8, true, w_norm);
    double norm_sum = 0.0, worst_norm = 0.0;
    for (int k = 0; k < 8; k++) {
        const double ref = (exp((double)logits[order[k]] - mx) / sum) / top_sum;
        const double diff = fabs((double)w_norm[k] - ref);
        if (diff > worst_norm) worst_norm = diff;
        norm_sum += w_norm[k];
    }
    CHECK(worst_norm < 1e-6 && fabs(norm_sum - 1.0) < 1e-5,
          "vitna_route_softmax_exact renormalized matches double softmax and sums to 1 (worst %.2e, sum %.7f)",
          worst_norm, norm_sum);

    /* Sigmoid routing with renormalization and scaling factor (DeepSeek-V3 style). */
    float w_sig[8], w_sig_rep[8];
    vitna_route_sigmoid_exact(logits, 64, order, 8, true, 2.5f, w_sig);
    vitna_route_sigmoid_exact(logits, 64, order, 8, true, 2.5f, w_sig_rep);
    CHECK(memcmp(w_sig, w_sig_rep, sizeof(w_sig)) == 0, "vitna_route_sigmoid_exact is repeatable bit for bit");
    double sig_sum = 0.0, sig_ref_sum = 0.0, worst_sig = 0.0;
    for (int k = 0; k < 8; k++) sig_ref_sum += 1.0 / (1.0 + exp(-(double)logits[order[k]]));
    for (int k = 0; k < 8; k++) {
        const double ref = (1.0 / (1.0 + exp(-(double)logits[order[k]]))) / sig_ref_sum * 2.5;
        const double diff = fabs((double)w_sig[k] - ref);
        if (diff > worst_sig) worst_sig = diff;
        sig_sum += w_sig[k];
    }
    CHECK(worst_sig < 1e-5 && fabs(sig_sum - 2.5) < 1e-5,
          "vitna_route_sigmoid_exact matches double sigmoid*2.5 (worst %.2e, sum %.7f)", worst_sig, sig_sum);
}

static void test_rope(void) {
    const size_t hd = 64;
    float v[64], w[64], cs[32], sn[32];
    const double theta = 100000.0;
    for (size_t pos = 0; pos < 300; pos += 37) {
        for (size_t i = 0; i < hd; i++) v[i] = w[i] = rnd_f(-3.0f, 3.0f);
        for (size_t j = 0; j < hd / 2; j++) {
            double a = (double)pos * pow(theta, -(double)(2 * j) / (double)hd);
            cs[j] = (float)cos(a);
            sn[j] = (float)sin(a);
        }
        vitna_rope_half(v, hd, cs, sn);
        double worst = 0;
        for (size_t j = 0; j < hd / 2; j++) {
            double a = (double)pos * pow(theta, -(double)(2 * j) / (double)hd);
            double e0 = w[j] * cos(a) - w[j + hd / 2] * sin(a);
            double e1 = w[j + hd / 2] * cos(a) + w[j] * sin(a);
            worst = fmax(worst, fmax(fabs(v[j] - e0), fabs(v[j + hd / 2] - e1)));
        }
        CHECK(worst < 1e-5, "half-split rotation at position %zu: %.2e", pos, worst);

        /* kv_cache.c's interleaved rotation, which the Llama forward pass
         * does not use: pairs (2j, 2j + 1) turned by pos / theta^(2j / d). */
        for (size_t i = 0; i < hd; i++) v[i] = w[i];
        vitna_rope_apply(v, hd, pos, (float)theta);
        worst = 0;
        for (size_t j = 0; j < hd / 2; j++) {
            double a = (double)pos / pow(theta, (double)(2 * j) / (double)hd);
            double e0 = w[2 * j] * cos(a) - w[2 * j + 1] * sin(a);
            double e1 = w[2 * j] * sin(a) + w[2 * j + 1] * cos(a);
            worst = fmax(worst, fmax(fabs(v[2 * j] - e0), fabs(v[2 * j + 1] - e1)));
        }
        /* A float32 angle of up to 300 radians is good to about 3e-5. */
        CHECK(worst < 1e-3, "interleaved rotation at position %zu: %.2e", pos, worst);
    }
}

static void test_rmsnorm_and_swiglu(void) {
    const size_t dims[] = { 7, 17, 576, 1537 };
    for (size_t k = 0; k < 4; k++) {
        size_t n = dims[k];
        float* x = (float*)malloc(n * sizeof(float));
        float* w = (float*)malloc(n * sizeof(float));
        float* y = (float*)malloc(n * sizeof(float));
        double ss = 0;
        for (size_t i = 0; i < n; i++) {
            x[i] = rnd_f(-4.0f, 4.0f);
            w[i] = rnd_f(0.5f, 1.5f);
            ss += (double)x[i] * x[i];
        }
        vitna_rmsnorm(x, w, y, n, 1e-5f);
        double inv = 1.0 / sqrt(ss / (double)n + 1e-5);
        double worst = 0, largest = 0;
        for (size_t i = 0; i < n; i++) {
            double e = x[i] * inv * w[i];
            worst = fmax(worst, fabs(y[i] - e));
            largest = fmax(largest, fabs(e));
        }
        CHECK(worst / largest < 1e-6, "rmsnorm over %zu: error %.2e of the largest output", n, worst / largest);
        free(x); free(w); free(y);
    }
    float gu[16], out[8], a[8], b[8], c[8];
    for (int i = 0; i < 8; i++) { gu[i] = a[i] = rnd_f(-6.0f, 6.0f); gu[8 + i] = b[i] = rnd_f(-2.0f, 2.0f); }
    vitna_swiglu(gu, out, 8);
    vitna_silu_mul(a, b, c, 8);
    double worst = 0;
    for (int i = 0; i < 8; i++) {
        double e = a[i] / (1.0 + exp(-a[i])) * b[i];
        worst = fmax(worst, fmax(fabs(out[i] - e), fabs(c[i] - e)));
    }
    CHECK(worst < 1e-5, "silu(gate) * up: %.2e", worst);
}

/* The quantized matrix-vector products, each against a decoding of the
 * format its header describes, in double precision. */
static void test_quantized_gemv(void) {
    const size_t rows = 9, cols = 256, group = 64;
    const size_t groups = rows * cols / group;
    float* scales = (float*)malloc(groups * sizeof(float));
    float* x = (float*)malloc(cols * sizeof(float));
    float* y = (float*)malloc(rows * sizeof(float));
    for (size_t i = 0; i < groups; i++) scales[i] = rnd_f(0.01f, 0.1f);
    for (size_t c = 0; c < cols; c++) x[c] = rnd_f(-1.0f, 1.0f);

    /* int8: one signed byte per weight. */
    int8_t* w8 = (int8_t*)malloc(rows * cols);
    for (size_t i = 0; i < rows * cols; i++) w8[i] = (int8_t)(rnd_u32() & 0xFF);
    vitna_gemv_int8(w8, scales, group, x, y, rows, cols);
    double worst8 = 0;
    for (size_t r = 0; r < rows; r++) {
        double ref = 0;
        for (size_t c = 0; c < cols; c++) ref += w8[r * cols + c] * (double)scales[r * cols / group + c / group] * x[c];
        worst8 = fmax(worst8, fabs(y[r] - ref));
    }
    CHECK(worst8 < 1e-3, "int8 GEMV against its format: %.2e", worst8);

    /* int4: two per byte, low nibble first, stored with an offset of 8. */
    uint8_t* w4 = (uint8_t*)malloc(rows * cols / 2);
    for (size_t i = 0; i < rows * cols / 2; i++) w4[i] = (uint8_t)rnd_u32();
    vitna_gemv_int4(w4, scales, group, x, y, rows, cols);
    double worst4 = 0;
    for (size_t r = 0; r < rows; r++) {
        double ref = 0;
        for (size_t c = 0; c < cols; c++) {
            uint8_t byte = w4[(r * cols + c) / 2];
            int q = ((c % 2) ? (byte >> 4) : (byte & 0x0F)) - 8;
            ref += q * (double)scales[r * cols / group + c / group] * x[c];
        }
        worst4 = fmax(worst4, fabs(y[r] - ref));
    }
    CHECK(worst4 < 1e-3, "int4 GEMV against its format: %.2e", worst4);

    /* int3: eight per three bytes, least significant bits first, offset 4. */
    uint8_t* w3 = (uint8_t*)malloc(rows * cols / 8 * 3);
    for (size_t i = 0; i < rows * cols / 8 * 3; i++) w3[i] = (uint8_t)rnd_u32();
    vitna_gemv_int3(w3, scales, group, x, y, rows, cols);
    double worst3 = 0;
    for (size_t r = 0; r < rows; r++) {
        double ref = 0;
        for (size_t c = 0; c < cols; c++) {
            const uint8_t* p = w3 + r * (cols / 8 * 3) + (c / 8) * 3;
            uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            int q = (int)((v >> (3 * (c % 8))) & 7) - 4;
            ref += q * (double)scales[r * cols / group + c / group] * x[c];
        }
        worst3 = fmax(worst3, fabs(y[r] - ref));
    }
    CHECK(worst3 < 1e-3, "int3 GEMV against its format: %.2e", worst3);

    /* int2: four per byte, least significant bits first, offset 2. */
    uint8_t* w2 = (uint8_t*)malloc(rows * cols / 4);
    for (size_t i = 0; i < rows * cols / 4; i++) w2[i] = (uint8_t)rnd_u32();
    vitna_gemv_int2(w2, scales, group, x, y, rows, cols);
    double worst2 = 0;
    for (size_t r = 0; r < rows; r++) {
        double ref = 0;
        for (size_t c = 0; c < cols; c++) {
            int q = (int)((w2[(r * cols + c) / 4] >> (2 * (c % 4))) & 3) - 2;
            ref += q * (double)scales[r * cols / group + c / group] * x[c];
        }
        worst2 = fmax(worst2, fabs(y[r] - ref));
    }
    CHECK(worst2 < 1e-3, "int2 GEMV against its format: %.2e", worst2);

    free(scales); free(x); free(y); free(w8); free(w4); free(w3); free(w2);
}

/* --- SHA-256, against FIPS 180-2's examples --- */

static void sha_hex(const void* data, size_t n, size_t chunk, char out[65]) {
    vitna_sha256_ctx_t ctx;
    vitna_sha256_init(&ctx);
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i = 0; i < n; i += chunk) vitna_sha256_update(&ctx, p + i, (n - i < chunk) ? n - i : chunk);
    vitna_sha256_final_hex(&ctx, out);
}

static void test_sha256(void) {
    char hex[65];
    sha_hex("", 0, 1, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0, "SHA-256 of nothing: %s", hex);
    sha_hex("abc", 3, 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0, "SHA-256 of abc: %s", hex);
    const char* two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    sha_hex(two, strlen(two), 7, hex);
    CHECK(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0, "SHA-256 of the two-block example, fed 7 bytes at a time: %s", hex);
    char* million = (char*)malloc(1000000);
    memset(million, 'a', 1000000);
    sha_hex(million, 1000000, 4093, hex);
    CHECK(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0, "SHA-256 of a million a's: %s", hex);
    free(million);
}

/* --- Clock --- */

static void test_clock(void) {
    /* Windows' performance counter usually runs at 10 MHz. ticks * 1e9 used
     * to overflow 64 bits past 2^64 / 1e9 ticks, 31 minutes after boot. */
    const uint64_t f = 10000000ULL;
    const uint64_t wrap = 18446744073ULL; /* 2^64 / 1e9, rounded down */
    CHECK(vitna_ticks_to_nanos(0, f) == 0, "no ticks, no time");
    CHECK(vitna_ticks_to_nanos(3, f) == 300, "a 10 MHz tick is 100 ns");
    CHECK(vitna_ticks_to_nanos(f, f) == 1000000000ULL, "10 million ticks are a second");
    const uint64_t before = vitna_ticks_to_nanos(wrap - 1, f);
    const uint64_t after = vitna_ticks_to_nanos(wrap + 1, f);
    CHECK(before == 1844674407200ULL && after == 1844674407400ULL, "past the old wrap the clock runs on: %llu, then %llu",
          (unsigned long long)before, (unsigned long long)after);
    CHECK(vitna_ticks_to_nanos(86400ULL * f, f) == 86400ULL * 1000000000ULL, "a day of ticks at 10 MHz is exact");
    const uint64_t g = 3000000000ULL;
    CHECK(vitna_ticks_to_nanos(86400ULL * g + g / 2, g) == 86400500000000ULL, "and a day and half a second at 3 GHz");
    const uint64_t t0 = vitna_time_nanos();
    const uint64_t t1 = vitna_time_nanos();
    CHECK(t1 >= t0, "the clock does not run backwards");
}

/* --- Sampling --- */

static void test_sampler(void) {
    float tied[5] = { 1.0f, 3.0f, 2.0f, 3.0f, -1.0f };
    CHECK(vitna_argmax(tied, 5) == 1, "argmax takes the lowest id among ties");

    float logits[3] = { logf(0.7f), logf(0.2f), logf(0.1f) };
    vitna_sampler_t s;
    vitna_sampler_init(&s, 3, 42);
    vitna_sampling_t greedy = { 0.0f, 0, 1.0f, 0 };
    CHECK(vitna_sample(&s, logits, &greedy) == 0, "temperature 0 is greedy");
    vitna_sampling_t k1 = { 1.0f, 1, 1.0f, 0 };
    CHECK(vitna_sample(&s, logits, &k1) == 0, "top-k 1 is greedy");
    vitna_sampling_t p_small = { 1.0f, 0, 0.5f, 0 };
    CHECK(vitna_sample(&s, logits, &p_small) == 0, "top-p 0.5 keeps only the 0.7 token");

    vitna_sampling_t plain = { 1.0f, 0, 1.0f, 0 };
    int counts[3] = { 0, 0, 0 };
    const int n = 40000;
    for (int i = 0; i < n; i++) counts[vitna_sample(&s, logits, &plain)]++;
    CHECK(fabs(counts[0] / (double)n - 0.7) < 0.015 && fabs(counts[1] / (double)n - 0.2) < 0.015 && fabs(counts[2] / (double)n - 0.1) < 0.015,
          "temperature 1 draws in proportion: %d %d %d of %d", counts[0], counts[1], counts[2], n);

    vitna_sampling_t p9 = { 1.0f, 0, 0.85f, 0 };
    counts[0] = counts[1] = counts[2] = 0;
    for (int i = 0; i < n; i++) counts[vitna_sample(&s, logits, &p9)]++;
    CHECK(counts[2] == 0 && fabs(counts[0] / (double)n - 0.7 / 0.9) < 0.015, "top-p 0.85 keeps the 0.7 and 0.2 tokens, renormalized: %d %d %d", counts[0], counts[1], counts[2]);

    /* The same seed gives the same draws. */
    vitna_sampler_t a, b;
    vitna_sampler_init(&a, 3, 7);
    vitna_sampler_init(&b, 3, 7);
    bool same = true;
    for (int i = 0; i < 100; i++) same = same && vitna_sample(&a, logits, &plain) == vitna_sample(&b, logits, &plain);
    CHECK(same, "a seed reproduces its draws");
    vitna_sampler_free(&a);
    vitna_sampler_free(&b);
    vitna_sampler_free(&s);
}

/* The sampler as it was before its radix sort, kept as the statement of what
 * it must draw: the same arithmetic, with qsort ordering the ids by
 * probability, largest first, lower id first on ties. u is the uniform draw
 * the sampler would take from its generator. */
static const float* g_ref_probs;
static int ref_by_prob_desc(const void* a, const void* b) {
    int32_t ia = *(const int32_t*)a, ib = *(const int32_t*)b;
    if (g_ref_probs[ia] > g_ref_probs[ib]) return -1;
    if (g_ref_probs[ia] < g_ref_probs[ib]) return 1;
    return (ia > ib) - (ia < ib);
}

static int32_t ref_sample(float* probs, int32_t* order, size_t n, const float* logits, const vitna_sampling_t* cfg, double u01) {
    float max = logits[0];
    for (size_t i = 1; i < n; i++) if (logits[i] > max) max = logits[i];
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        probs[i] = expf((logits[i] - max) / cfg->temperature);
        sum += probs[i];
        order[i] = (int32_t)i;
    }
    for (size_t i = 0; i < n; i++) probs[i] = (float)(probs[i] / sum);
    g_ref_probs = probs;
    qsort(order, n, sizeof(int32_t), ref_by_prob_desc);
    size_t keep = (cfg->top_k > 0 && cfg->top_k < n) ? cfg->top_k : n;
    double kept_mass = 0.0;
    for (size_t i = 0; i < keep; i++) kept_mass += probs[order[i]];
    if (cfg->top_p > 0.0f && cfg->top_p < 1.0f) {
        double cum = 0.0;
        size_t cut = keep;
        for (size_t i = 0; i < keep; i++) {
            cum += probs[order[i]] / kept_mass;
            if (cum >= cfg->top_p) {
                cut = i + 1;
                break;
            }
        }
        keep = cut;
        kept_mass = 0.0;
        for (size_t i = 0; i < keep; i++) kept_mass += probs[order[i]];
    }
    double u = u01 * kept_mass;
    double cum = 0.0;
    for (size_t i = 0; i < keep; i++) {
        cum += probs[order[i]];
        if (u < cum) return order[i];
    }
    return order[keep - 1];
}

/* Draws from vitna_sample against the reference, the same generator state
 * each time; returns how many differed. */
static int sample_mismatches(const float* logits, size_t n, const vitna_sampling_t* cfg, int draws, uint64_t seed) {
    vitna_sampler_t s, rng;
    float* probs = (float*)malloc(n * sizeof(float));
    int32_t* order = (int32_t*)malloc(n * sizeof(int32_t));
    if (!probs || !order || !vitna_sampler_init(&s, n, seed) || !vitna_sampler_init(&rng, 1, seed)) {
        free(probs);
        free(order);
        return draws;
    }
    int bad = 0;
    for (int d = 0; d < draws; d++) {
        const int32_t got = vitna_sample(&s, logits, cfg);
        const int32_t want = ref_sample(probs, order, n, logits, cfg, vitna_sampler_uniform(&rng));
        bad += got != want;
    }
    vitna_sampler_free(&s);
    vitna_sampler_free(&rng);
    free(probs);
    free(order);
    return bad;
}

static void test_sampler_matches_reference(void) {
    const float temps[] = { 0.7f, 1.0f, 1.5f };
    const size_t ks[] = { 0, 1, 5, 50 };
    const float ps[] = { 1.0f, 0.99f, 0.9f, 0.5f };

    /* A vocabulary of SmolLM2's size, logits spread as a model's are. */
    const size_t big = 49152;
    float* logits = (float*)malloc(big * sizeof(float));
    for (size_t i = 0; i < big; i++) logits[i] = rnd_f(-12.0f, 8.0f);
    for (int t = 0; t < 3; t++) {
        const vitna_sampling_t cfg = { temps[t], t == 1 ? 50u : 0u, t == 2 ? 0.9f : 1.0f, 0 };
        const int bad = sample_mismatches(logits, big, &cfg, 12, 100 + t);
        CHECK(bad == 0, "49,152 logits, temperature %.1f: %d of 12 draws differ from the qsort sampler", temps[t], bad);
    }

    /* Many exact ties: logits from a handful of values, so equal
     * probabilities are everywhere and the lower id must come first. */
    const size_t mid = 3000;
    for (size_t i = 0; i < mid; i++) logits[i] = (float)(rnd_u32() % 7) * 0.5f;
    /* Probabilities that underflow to zero, and subnormal ones. */
    float* extreme = (float*)malloc(mid * sizeof(float));
    for (size_t i = 0; i < mid; i++) {
        const uint32_t r = rnd_u32() % 5;
        extreme[i] = r == 0 ? -1.0e4f : r == 1 ? rnd_f(-104.0f, -86.0f) : r == 2 ? 0.0f : rnd_f(-20.0f, 2.0f);
    }
    int configs = 0, bad_ties = 0, bad_extreme = 0;
    for (int t = 0; t < 3; t++) {
        for (int k = 0; k < 4; k++) {
            for (int p = 0; p < 4; p++) {
                const vitna_sampling_t cfg = { temps[t], ks[k], ps[p], 0 };
                bad_ties += sample_mismatches(logits, mid, &cfg, 40, 1000 + configs);
                bad_extreme += sample_mismatches(extreme, mid, &cfg, 40, 2000 + configs);
                configs++;
            }
        }
    }
    CHECK(bad_ties == 0, "logits with many ties: %d of %d draws differ from the qsort sampler", bad_ties, configs * 40);
    CHECK(bad_extreme == 0, "zero and subnormal probabilities: %d of %d draws differ from the qsort sampler", bad_extreme, configs * 40);

    /* All equal: every setting that keeps one token keeps the lowest id. */
    for (size_t i = 0; i < 10; i++) logits[i] = 1.25f;
    vitna_sampler_t s;
    vitna_sampler_init(&s, 10, 5);
    const vitna_sampling_t top1 = { 1.0f, 1, 1.0f, 0 };
    bool lowest = true;
    for (int d = 0; d < 20; d++) lowest = lowest && vitna_sample(&s, logits, &top1) == 0;
    CHECK(lowest, "equal logits, top-k 1: the lowest id every time");
    vitna_sampler_free(&s);
    free(extreme);
    free(logits);
}

/* --- JSON output, UTF-8 boundaries and ChatML, for the HTTP API --- */

/* --- Experts read from the drive --- */

/* The byte at offset o of test file f: a pattern no two nearby offsets share. */
static unsigned char pattern_byte(size_t f, uint64_t o) {
    return (unsigned char)((o * 131u + f * 17u + (o >> 8)) & 0xFF);
}

static bool part_is(const void* data, size_t f, uint64_t offset, uint64_t length) {
    const unsigned char* p = (const unsigned char*)data;
    for (uint64_t i = 0; i < length; i++) {
        if (p[i] != pattern_byte(f, offset + i)) return false;
    }
    return true;
}

static void test_expert_stream(void) {
    /* Two files whose sizes are not sector multiples. */
    const char* paths[2] = { "vitna-unit-test-experts-a.bin", "vitna-unit-test-experts-b.bin" };
    const size_t sizes[2] = { 3 * 4096 + 1000, 2 * 4096 + 77 };
    for (size_t f = 0; f < 2; f++) {
        unsigned char* bytes = (unsigned char*)malloc(sizes[f]);
        for (size_t i = 0; i < sizes[f]; i++) bytes[i] = pattern_byte(f, i);
        CHECK(write_file(paths[f], bytes, sizes[f]), "write test file %zu", f);
        free(bytes);
    }
    /* p0: one part, starting mid-sector and crossing one. p1: three parts that
     * follow one another, given out of order: one run. p2: parts in both
     * files. p3: a part ending at the end of its file. p4: past it. */
    const vitna_expert_place_t places[5] = {
        { { { 0, 100, 5000 } }, 1 },
        { { { 0, 5400, 200 }, { 0, 5100, 300 }, { 0, 5600, 1000 } }, 3 },
        { { { 1, 10, 50 }, { 0, 9000, 3000 } }, 2 },
        { { { 1, 8100, 169 } }, 1 },
        { { { 0, 13000, 1000 } }, 1 },
    };
    CHECK(vitna_expert_stream_slot_bytes_for(places, 4, 2) == 8192, "the widest place, in whole sectors: 8192 bytes");
    const vitna_extent_t empty = { 0, 0, 0 };
    const vitna_expert_place_t bad = { { empty }, 1 };
    CHECK(vitna_expert_stream_slot_bytes_for(&bad, 1, 2) == 0, "an empty part is not a place");

    char err[256] = "";
    vitna_expert_stream_t* s = vitna_expert_stream_open(paths, 2, places, 5, 4, 2, err, sizeof(err));
    CHECK(s != NULL, "the stream opens its files for direct I/O: %s", err);
    if (s) {
        vitna_expert_data_t d[2];
        uint32_t ids[2];
        bool ok = true;
        for (uint32_t p = 0; p < 4; p++) {
            ids[0] = p;
            ok = vitna_expert_stream_acquire(s, ids, 1, d) && ok;
            const vitna_expert_place_t* pl = &places[p];
            for (size_t j = 0; j < pl->n_parts; j++) {
                CHECK(part_is(d[0].part[j], pl->part[j].file, pl->part[j].offset, pl->part[j].length), "place %u part %zu holds its bytes", p, j);
            }
            vitna_expert_stream_release(s, ids, 1);
        }
        CHECK(ok, "four places are read");
        vitna_expert_stream_stats_t st = vitna_expert_stream_stats(s);
        CHECK(st.acquired == 4 && st.misses == 4 && st.hits == 0 && st.reads == 5, "four misses, read in five runs (p2's two files)");

        ids[0] = 3;
        ids[1] = 0;
        CHECK(vitna_expert_stream_acquire(s, ids, 2, d) && part_is(d[1].part[0], 0, 100, 5000), "held twice over, still there");
        vitna_expert_stream_release(s, ids, 2);
        st = vitna_expert_stream_stats(s);
        CHECK(st.hits == 2 && st.misses == 4, "what the cache holds is not read again");

        ids[0] = 4;
        CHECK(!vitna_expert_stream_acquire(s, ids, 1, d), "a part past the end of its file is a failed read");
        ids[0] = 0;
        CHECK(vitna_expert_stream_acquire(s, ids, 1, d) && part_is(d[0].part[0], 0, 100, 5000), "and the stream goes on");
        vitna_expert_stream_release(s, ids, 1);
        vitna_expert_stream_close(s);
    }

    /* A prefetch is read without anyone waiting, and counted when used. */
    s = vitna_expert_stream_open(paths, 2, places, 5, 4, 2, err, sizeof(err));
    if (s) {
        uint32_t ids[1] = { 2 };
        vitna_expert_data_t d[1];
        vitna_expert_stream_prefetch(s, ids, 1);
        CHECK(vitna_expert_stream_acquire(s, ids, 1, d) && part_is(d[0].part[1], 0, 9000, 3000), "a prefetched place holds its bytes");
        vitna_expert_stream_release(s, ids, 1);
        const vitna_expert_stream_stats_t st = vitna_expert_stream_stats(s);
        CHECK(st.prefetched == 1 && st.prefetch_used == 1 && st.misses == 0 && st.hits + st.in_flight == 1, "the prefetch served the acquisition");
        vitna_expert_stream_close(s);
    }
    /* hold_ready, which the GPU's guess copies from: it holds only a place
     * already read, starts no read and counts no acquisition, and what it
     * holds keeps its slot. Two slots, so p0 held leaves one for the rest. */
    s = vitna_expert_stream_open(paths, 2, places, 5, 2, 1, err, sizeof(err));
    if (s) {
        vitna_expert_data_t d[1];
        const uint32_t p0 = 0, others[2] = { 1, 3 };
        CHECK(!vitna_expert_stream_hold_ready(s, p0, d), "a place not read is not held");
        vitna_expert_stream_stats_t st = vitna_expert_stream_stats(s);
        CHECK(st.reads == 0 && st.acquired == 0 && st.misses == 0, "and nothing is read for it");
        bool ok = vitna_expert_stream_acquire(s, &p0, 1, d);
        vitna_expert_stream_release(s, &p0, 1);
        CHECK(ok && vitna_expert_stream_hold_ready(s, p0, d) && part_is(d[0].part[0], 0, 100, 5000), "a place read is held, with its bytes");
        for (size_t i = 0; i < 2; i++) {
            ok = vitna_expert_stream_acquire(s, &others[i], 1, d) && ok;
            vitna_expert_stream_release(s, &others[i], 1);
        }
        CHECK(ok && vitna_expert_stream_hold_ready(s, p0, d) && part_is(d[0].part[0], 0, 100, 5000),
              "held, it keeps its slot while two other places pass through the other");
        st = vitna_expert_stream_stats(s);
        CHECK(st.acquired == 3 && st.misses == 3, "only the acquisitions count: %llu acquired", (unsigned long long)st.acquired);
        vitna_expert_stream_release(s, &p0, 1);
        vitna_expert_stream_release(s, &p0, 1);
        size_t bytes = 0;
        const void* mem = vitna_expert_stream_memory(s, &bytes);
        CHECK(mem != NULL && bytes == 2 * 8192 && vitna_expert_stream_slots(s) == 2, "the slots are one block of 2 x 8192 bytes");
        vitna_expert_stream_close(s);
    }
    /* Two slots. The least used is given up first: p0, used twice, outlasts
     * p1, used once and more recently, which the least recently used would
     * have kept instead. */
    s = vitna_expert_stream_open(paths, 2, places, 5, 2, 1, err, sizeof(err));
    if (s) {
        const uint32_t sequence[5] = { 0, 0, 1, 3, 0 };
        vitna_expert_data_t d[1];
        bool ok = true;
        for (size_t i = 0; i < 5; i++) {
            ok = vitna_expert_stream_acquire(s, &sequence[i], 1, d) && ok;
            vitna_expert_stream_release(s, &sequence[i], 1);
        }
        const vitna_expert_stream_stats_t st = vitna_expert_stream_stats(s);
        CHECK(ok && st.misses == 3 && st.hits == 2, "p3 takes p1's slot, not p0's: %llu misses, %llu hits",
              (unsigned long long)st.misses, (unsigned long long)st.hits);
        vitna_expert_stream_close(s);
    }
    const char* missing[1] = { "vitna-unit-test-no-such-file.bin" };
    CHECK(vitna_expert_stream_open(missing, 1, places, 1, 4, 1, err, sizeof(err)) == NULL && strstr(err, "direct I/O") != NULL,
          "a file that cannot be opened is refused with the reason: %s", err);
    remove(paths[0]);
    remove(paths[1]);
}

static void test_api_helpers(void) {
    vitna_strbuf_t sb;
    vitna_sb_init(&sb);
    const unsigned char in[] = "a\"b\\c\n\x01\xC3\xA9\xFF\xE6\x9D";
    vitna_sb_json_string(&sb, in, sizeof(in) - 1);
    /* quote, backslash and newline escaped, U+0001 as \u0001, e-acute kept,
     * a stray byte and a cut-off three-byte sequence each as U+FFFD */
    const char* want = "\"a\\\"b\\\\c\\n\\u0001\xC3\xA9\\ufffd\\ufffd\\ufffd\"";
    CHECK(sb.ok && strcmp(sb.data, want) == 0, "JSON string escaping: got %s", sb.data ? sb.data : "(null)");
    vitna_sb_free(&sb);

    const unsigned char euro[] = { 'x', 0xE2, 0x82, 0xAC };
    CHECK(vitna_utf8_complete_prefix(euro, 4) == 4, "a whole character is complete");
    CHECK(vitna_utf8_complete_prefix(euro, 3) == 1 && vitna_utf8_complete_prefix(euro, 2) == 1, "a character cut short is held back");
    const unsigned char rocket[] = { 0xF0, 0x9F, 0x9A, 0x80 };
    CHECK(vitna_utf8_complete_prefix(rocket, 3) == 0 && vitna_utf8_complete_prefix(rocket, 4) == 4, "four-byte characters");

    const char* roles[] = { "system", "user" };
    const char* contents[] = { "Be brief.", "Hi" };
    char* out = NULL;
    size_t n = 0;
    CHECK(vitna_chatml_format(roles, contents, 2, &out, &n) &&
          strcmp(out, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n") == 0,
          "ChatML formatting");
    free(out);
}

/* --- The JSON-object prefix check behind JSON mode --- */

/* Whether every byte of s is accepted, and whether the object is then complete. */
static void pfx_run(const char* s, size_t n, bool* all, bool* complete) {
    vitna_jsonpfx_t p;
    vitna_jsonpfx_init(&p);
    *all = vitna_jsonpfx_feed(&p, (const unsigned char*)s, n);
    *complete = *all && vitna_jsonpfx_complete(&p);
}

/* A random JSON value into sb, nested at most depth deep, with some whitespace. */
static void rand_ws(vitna_strbuf_t* sb) {
    static const char* ws[] = { "", "", "", " ", "\n", "  ", "\t", "\r\n" };
    vitna_sb_puts(sb, ws[rnd_u32() % 8]);
}

static void rand_string(vitna_strbuf_t* sb) {
    static const char* parts[] = { "a", "key", " ", "\\\"", "\\\\", "\\n", "\\u00e9", "\\uD83D\\uDE80", "\xC3\xA9", "\xE6\x9D\xB1", "\xF0\x9F\x9A\x80", "}", "{", "]", ",", ":", "1" };
    vitna_sb_puts(sb, "\"");
    size_t n = rnd_u32() % 5;
    for (size_t i = 0; i < n; i++) vitna_sb_puts(sb, parts[rnd_u32() % 17]);
    vitna_sb_puts(sb, "\"");
}

static void rand_value(vitna_strbuf_t* sb, int depth, bool object) {
    int kind = object ? 0 : (int)(rnd_u32() % (depth > 0 ? 7 : 5));
    static const char* numbers[] = { "0", "-0", "12", "-7.25", "3e8", "1E-5", "0.5e+2", "-10.0" };
    static const char* literals[] = { "true", "false", "null" };
    switch (kind) {
        case 0: case 5: {
            vitna_sb_puts(sb, "{");
            size_t n = rnd_u32() % 4;
            for (size_t i = 0; i < n; i++) {
                if (i) vitna_sb_puts(sb, ",");
                rand_ws(sb);
                rand_string(sb);
                rand_ws(sb);
                vitna_sb_puts(sb, ":");
                rand_ws(sb);
                rand_value(sb, depth - 1, false);
                rand_ws(sb);
            }
            if (n == 0) rand_ws(sb);
            vitna_sb_puts(sb, "}");
            break;
        }
        case 6: {
            vitna_sb_puts(sb, "[");
            size_t n = rnd_u32() % 4;
            for (size_t i = 0; i < n; i++) {
                if (i) vitna_sb_puts(sb, ",");
                rand_ws(sb);
                rand_value(sb, depth - 1, false);
                rand_ws(sb);
            }
            vitna_sb_puts(sb, "]");
            break;
        }
        case 1: rand_string(sb); break;
        case 2: vitna_sb_puts(sb, numbers[rnd_u32() % 8]); break;
        default: vitna_sb_puts(sb, literals[rnd_u32() % 3]); break;
    }
}

static void test_jsonpfx(void) {
    bool all, complete;
    struct { const char* s; bool all; bool complete; } cases[] = {
        { "{}", true, true },
        { " {\"a\": 1}", true, true },
        { "{\"key\": 1}", true, true },            /* the old grammar.c rejected this at byte 2 */
        { "{\"a\": null, \"b\": [true, false, -0.5e3, \"}\"]}", true, true },
        { "{\"a\": \"}\"}", true, true },           /* a brace inside a string is text */
        { "{\"a\": {\"b\": [[], {}]}}", true, true },
        { "{\"a\": 1", true, false },               /* a prefix: accepted, not complete */
        { "{\"a\": tr", true, false },
        { "{\"a\": \"\\u00", true, false },
        { "{\"a\": 01}", false, false },           /* no leading zeros */
        { "{\"a\": tru}", false, false },
        { "{abc}", false, false },                 /* the old grammar.c accepted this */
        { "{\"a\" 1}", false, false },
        { "{\"a\": 1,}", false, false },           /* no trailing comma */
        { "[1, 2]", false, false },                /* the top level must be an object */
        { "{\"a\": \"x\ny\"}", false, false },     /* a raw newline in a string */
        { "{\"a\": \"\\q\"}", false, false },      /* not an escape */
        { "{\"a\": \"\xC0\xAF\"}", false, false }, /* overlong UTF-8 */
        { "{\"a\": \"\xED\xA0\x80\"}", false, false }, /* an encoded surrogate */
        { "{} x", false, false },                  /* nothing but whitespace after the object */
        { "{}   ", true, true },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        pfx_run(cases[i].s, strlen(cases[i].s), &all, &complete);
        CHECK(all == cases[i].all && complete == cases[i].complete, "jsonpfx on %s: accepted %d complete %d", cases[i].s, all, complete);
    }

    /* A run of whitespace is capped, so padding cannot go on forever. */
    char pad[64] = "{";
    memset(pad + 1, ' ', VITNA_JSONPFX_MAX_WS + 1);
    pfx_run(pad, 1 + VITNA_JSONPFX_MAX_WS, &all, &complete);
    CHECK(all, "whitespace up to the cap is accepted");
    pfx_run(pad, 2 + VITNA_JSONPFX_MAX_WS, &all, &complete);
    CHECK(!all, "whitespace past the cap is refused");

    /* The bytes allowed after `{"a":` are exactly those that can start a value, or whitespace. */
    vitna_jsonpfx_t p;
    vitna_jsonpfx_init(&p);
    vitna_jsonpfx_feed(&p, (const unsigned char*)"{\"a\":", 5);
    uint8_t allowed[32];
    vitna_jsonpfx_next_bytes(&p, allowed);
    const char* starts = " \t\n\r{[\"-0123456789tfn";
    int count = 0;
    for (int b = 0; b < 256; b++) count += (allowed[b >> 3] >> (b & 7)) & 1;
    bool all_starts = true;
    for (const char* c = starts; *c; c++) all_starts = all_starts && ((allowed[(unsigned char)*c >> 3] >> (*c & 7)) & 1);
    CHECK(all_starts && count == (int)strlen(starts), "next bytes after a colon: %d allowed", count);

    /* Random objects: every one is accepted byte by byte, and complete only at its end. */
    int bad = 0;
    for (int i = 0; i < 400; i++) {
        vitna_strbuf_t sb;
        vitna_sb_init(&sb);
        rand_value(&sb, 4, true);
        vitna_jsonpfx_t q;
        vitna_jsonpfx_init(&q);
        for (size_t k = 0; k < sb.len; k++) {
            if (!vitna_jsonpfx_feed(&q, (const unsigned char*)sb.data + k, 1) || (vitna_jsonpfx_complete(&q) != (k + 1 == sb.len))) {
                bad++;
                break;
            }
        }
        vitna_sb_free(&sb);
    }
    CHECK(bad == 0, "400 random objects accepted byte by byte, complete exactly at the end (%d failed)", bad);

    /* Random objects mutated by one ASCII byte: the check agrees with the
     * engine's JSON parser about which are complete objects. */
    int disagree = 0;
    static const char alphabet[] = "{}[]\":,-0123456789.eEtrufalsn \\u";
    for (int i = 0; i < 3000; i++) {
        vitna_strbuf_t sb;
        vitna_sb_init(&sb);
        rand_value(&sb, 3, true);
        size_t at = rnd_u32() % (sb.len + 1);
        char c = alphabet[rnd_u32() % (sizeof(alphabet) - 1)];
        int op = (int)(rnd_u32() % 3);
        vitna_strbuf_t m;
        vitna_sb_init(&m);
        vitna_sb_append(&m, sb.data, at);
        if (op != 2) vitna_sb_append(&m, &c, 1);                       /* insert, or replace */
        size_t skip = (op == 0) ? at : at + 1;                          /* op 1 and 2 drop the byte at `at` */
        if (skip < sb.len) vitna_sb_append(&m, sb.data + skip, sb.len - skip);
        pfx_run(m.data ? m.data : "", m.len, &all, &complete);
        char err[160];
        vitna_json_doc_t* doc = vitna_json_parse(m.data ? m.data : "", m.len, err, sizeof(err));
        bool parser_object = doc && vitna_json_root(doc)->type == VITNA_JSON_OBJECT;
        vitna_json_free(doc);
        /* A mutation can cut a multi-byte character in two. JSON text must
         * be UTF-8 (RFC 8259 section 8.1), and the prefix check holds to
         * that, while the engine's parser copies string bytes unchecked; so
         * where the text is not UTF-8 the check must refuse it, whatever the
         * parser says. */
        bool utf8 = vitna_utf8_complete_prefix((const unsigned char*)m.data, m.len) == m.len;
        for (size_t k = 0; utf8 && k < m.len;) {
            uint32_t cp;
            size_t l = vitna_utf8_decode((const unsigned char*)m.data + k, m.len - k, &cp);
            utf8 = cp < 0x110000;
            k += l;
        }
        bool expected = utf8 && parser_object;
        if (complete != expected) {
            if (disagree < 3) {
                fprintf(stderr, "  disagreement (check %d, parser %d, utf8 %d) on:", complete, parser_object, utf8);
                for (size_t k = 0; k < m.len; k++) {
                    unsigned char ch = (unsigned char)m.data[k];
                    if (ch >= 0x20 && ch < 0x7F) fputc(ch, stderr);
                    else fprintf(stderr, "\\x%02X", ch);
                }
                fputc('\n', stderr);
            }
            disagree++;
        }
        vitna_sb_free(&sb);
        vitna_sb_free(&m);
    }
    CHECK(disagree == 0, "3000 mutated objects: the prefix check and the parser agree (%d did not)", disagree);
}

/* --- ggml's block formats (quant.h) ---
 *
 * Each block is built here from the layout in quant.h's comment, written
 * out independently of quant.c: chosen scales and integers packed into
 * bytes, and the weights expected computed from them by the formula. */

static void put_u16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

static void test_quant(void) {
    /* float16 values exact in float32: 0.5, 0.25, 0.03125, -0.125 */
    const uint16_t H_HALF = 0x3800, H_QUARTER = 0x3400, H_32TH = 0x2800, H_NEG_8TH = 0xB000;

    /* Q8_0: d, then 32 int8. */
    uint8_t q8[34];
    put_u16(q8, H_NEG_8TH);
    int8_t q8v[32];
    for (int i = 0; i < 32; i++) { q8v[i] = (int8_t)(i * 9 - 128 + (i == 31 ? 127 - 151 : 0)); q8[2 + i] = (uint8_t)q8v[i]; }
    float out[256];
    vitna_dequant_q8_0(q8, out);
    int bad = 0;
    for (int i = 0; i < 32; i++) bad += out[i] != (float)q8v[i] * -0.125f;
    CHECK(bad == 0, "Q8_0: w = q * d (%d of 32 differ)", bad);

    /* Q4_K: d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of nibbles. */
    uint8_t q4[144];
    memset(q4, 0, sizeof(q4));
    put_u16(q4, H_HALF);
    put_u16(q4 + 2, H_QUARTER);
    uint8_t sc[8], mn[8], q4v[256];
    for (int j = 0; j < 8; j++) { sc[j] = (uint8_t)(7 * j + 5); mn[j] = (uint8_t)(63 - 6 * j); }
    uint8_t* s = q4 + 4;
    for (int j = 0; j < 4; j++) {
        s[j] = (uint8_t)((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
        s[j + 4] = (uint8_t)((mn[j] & 63) | ((mn[j + 4] >> 4) << 6));
        s[j + 8] = (uint8_t)((sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4));
    }
    for (int i = 0; i < 256; i++) {
        q4v[i] = (uint8_t)((i * 7 + 3) & 0x0F);
        const int g = i / 32, l = i % 32;
        q4[16 + 32 * (g / 2) + l] |= (uint8_t)(q4v[i] << ((g & 1) ? 4 : 0));
    }
    vitna_dequant_q4_k(q4, out);
    bad = 0;
    for (int i = 0; i < 256; i++) {
        const float d1 = 0.5f * (float)sc[i / 32], m1 = 0.25f * (float)mn[i / 32];
        const float p = d1 * (float)q4v[i];
        bad += out[i] != p - m1;
    }
    CHECK(bad == 0, "Q4_K: w = (d * scale) * q - (dmin * min), group by group (%d of 256 differ)", bad);

    /* Q2_K: 16 scale/min nibble bytes, 64 2-bit quant bytes, d, dmin. */
    uint8_t q2[84];
    memset(q2, 0, sizeof(q2));
    uint8_t sc2[16], mn2[16], q2v[256];
    for (int g = 0; g < 16; g++) {
        sc2[g] = (uint8_t)((g * 5 + 3) & 0x0F);
        mn2[g] = (uint8_t)((15 - g * 3) & 0x0F);
        q2[g] = (uint8_t)(sc2[g] | (mn2[g] << 4));
    }
    put_u16(q2 + 80, H_HALF);
    put_u16(q2 + 82, H_QUARTER);
    for (int i = 0; i < 256; i++) {
        q2v[i] = (uint8_t)((i * 13 + 1) & 0x03);
        const int h = i / 128, r = (i % 128) / 32, l = i % 32;
        q2[16 + 32 * h + l] |= (uint8_t)(q2v[i] << (2 * r));
    }
    vitna_dequant_q2_k(q2, out);
    bad = 0;
    for (int i = 0; i < 256; i++) {
        const float dl = 0.5f * (float)sc2[i / 16], ml = 0.25f * (float)mn2[i / 16];
        const float p = dl * (float)q2v[i];
        bad += out[i] != p - ml;
    }
    CHECK(bad == 0, "Q2_K: w = (d * scale) * q - (dmin * min), sixteen at a time (%d of 256 differ)", bad);

    /* Q3_K: 32 hmask bytes, 64 low 2-bit bytes, 12 packed 6-bit scales, d. */
    uint8_t q3[110];
    memset(q3, 0, sizeof(q3));
    int sc3[16], q3v[256];
    for (int g = 0; g < 16; g++) sc3[g] = (g * 7 + 5) % 64; /* 0..63 before -32 bias */
    uint8_t* s3 = q3 + 96;
    for (int b = 0; b < 4; b++) {
        s3[b] = (uint8_t)((sc3[b] & 0x0F) | ((sc3[8 + b] & 0x0F) << 4));
        s3[4 + b] = (uint8_t)((sc3[4 + b] & 0x0F) | ((sc3[12 + b] & 0x0F) << 4));
        s3[8 + b] = (uint8_t)(((sc3[b] >> 4) & 0x03) | (((sc3[4 + b] >> 4) & 0x03) << 2) |
                              (((sc3[8 + b] >> 4) & 0x03) << 4) | (((sc3[12 + b] >> 4) & 0x03) << 6));
    }
    /* Cross-check our 12-byte packing directly against ggml's aux[4] unpacker. */
    {
        uint32_t aux[4];
        memcpy(aux, s3, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const uint8_t* unpacked = (const uint8_t*)aux;
        int sbad = 0;
        for (int g = 0; g < 16; g++) sbad += (int)unpacked[g] != sc3[g];
        CHECK(sbad == 0, "Q3_K: 12-byte scale layout matches ggml aux[4] bit-unpacking (%d of 16 differ)", sbad);
    }
    put_u16(q3 + 108, H_32TH);
    for (int i = 0; i < 256; i++) {
        const int raw = (i * 5 + 2) & 0x07; /* 0..7 */
        q3v[i] = raw - 4;
        const int h = i / 128, r = (i % 128) / 32, l = i % 32;
        q3[32 + 32 * h + l] |= (uint8_t)((raw & 0x03) << (2 * r));
        if (raw & 0x04) q3[l] |= (uint8_t)(1u << (4 * h + r));
    }
    vitna_dequant_q3_k(q3, out);
    bad = 0;
    for (int i = 0; i < 256; i++) {
        const float dl = 0.03125f * (float)(sc3[i / 16] - 32);
        bad += out[i] != dl * (float)q3v[i];
    }
    CHECK(bad == 0, "Q3_K: w = (d * (scale - 32)) * (q - 4), sixteen at a time (%d of 256 differ)", bad);

    /* Q5_K: d, dmin, 12 packed scale/min bytes (same as Q4_K), 32 qh bytes, 128 qs bytes. */
    uint8_t q5[176];
    memset(q5, 0, sizeof(q5));
    memcpy(q5, q4, 16); /* reuse d, dmin, and 12 packed scale/min bytes from Q4_K */
    uint8_t q5v[256];
    for (int i = 0; i < 256; i++) {
        q5v[i] = (uint8_t)((i * 19 + 5) & 0x1F); /* 0..31 */
        const int g = i / 32, l = i % 32;
        q5[48 + 32 * (g / 2) + l] |= (uint8_t)((q5v[i] & 0x0F) << ((g & 1) ? 4 : 0));
        if (q5v[i] & 0x10) q5[16 + l] |= (uint8_t)(1u << g);
    }
    vitna_dequant_q5_k(q5, out);
    bad = 0;
    for (int i = 0; i < 256; i++) {
        const float d1 = 0.5f * (float)sc[i / 32], m1 = 0.25f * (float)mn[i / 32];
        const float p = d1 * (float)q5v[i];
        bad += out[i] != p - m1;
    }
    CHECK(bad == 0, "Q5_K: w = (d * scale) * q - (dmin * min), 5-bit q group by group (%d of 256 differ)", bad);

    /* Q6_K: 128 bytes of low nibbles, 64 of high pairs, 16 int8 scales, d. */
    uint8_t q6[210];
    memset(q6, 0, sizeof(q6));
    int8_t sc6[16];
    int q6v[256];
    for (int k = 0; k < 16; k++) { sc6[k] = (int8_t)(k * 11 - 80); q6[192 + k] = (uint8_t)sc6[k]; }
    put_u16(q6 + 208, H_32TH);
    for (int i = 0; i < 256; i++) {
        const int q = (i * 37 + 11) % 64; /* 0..63 */
        q6v[i] = q - 32;
        const int h = i / 128, r = (i % 128) / 32, l = i % 32;
        q6[64 * h + l + 32 * (r & 1)] |= (uint8_t)((q & 0x0F) << (4 * (r >> 1)));
        q6[128 + 32 * h + l] |= (uint8_t)(((q >> 4) & 0x03) << (2 * r));
    }
    vitna_dequant_q6_k(q6, out);
    bad = 0;
    for (int i = 0; i < 256; i++) {
        const float ds = 0.03125f * (float)sc6[i / 16];
        bad += out[i] != ds * (float)q6v[i];
    }
    CHECK(bad == 0, "Q6_K: w = (d * scale) * (q - 32), sixteen at a time (%d of 256 differ)", bad);

    /* Sizes, and blocks run together. */
    CHECK(vitna_row_bytes(VITNA_DTYPE_Q8_0, 64) == 68 && vitna_row_bytes(VITNA_DTYPE_Q2_K, 512) == 168 &&
          vitna_row_bytes(VITNA_DTYPE_Q3_K, 256) == 110 && vitna_row_bytes(VITNA_DTYPE_Q4_K, 512) == 288 &&
          vitna_row_bytes(VITNA_DTYPE_Q5_K, 256) == 176 && vitna_row_bytes(VITNA_DTYPE_Q6_K, 256) == 210 &&
          vitna_row_bytes(VITNA_DTYPE_BF16, 3) == 6,
          "row sizes are whole blocks");
    CHECK(vitna_row_bytes(VITNA_DTYPE_Q2_K, 100) == 0 && vitna_row_bytes(VITNA_DTYPE_Q3_K, 100) == 0 &&
          vitna_row_bytes(VITNA_DTYPE_Q4_K, 100) == 0 && vitna_row_bytes(VITNA_DTYPE_Q5_K, 100) == 0 &&
          vitna_row_bytes(VITNA_DTYPE_Q8_0, 33) == 0,
          "a row of part of a block has no size");
    CHECK(vitna_dtype_size(VITNA_DTYPE_Q2_K) == 0 && vitna_dtype_size(VITNA_DTYPE_Q3_K) == 0 &&
          vitna_dtype_size(VITNA_DTYPE_Q4_K) == 0 && vitna_dtype_size(VITNA_DTYPE_Q5_K) == 0 &&
          strcmp(vitna_dtype_name(VITNA_DTYPE_Q2_K), "Q2_K") == 0 &&
          strcmp(vitna_dtype_name(VITNA_DTYPE_Q3_K), "Q3_K") == 0 &&
          strcmp(vitna_dtype_name(VITNA_DTYPE_Q5_K), "Q5_K") == 0 &&
          strcmp(vitna_dtype_name(VITNA_DTYPE_Q6_K), "Q6_K") == 0,
          "a block format has no element size");
    uint8_t two[288];
    memcpy(two, q4, 144);
    memcpy(two + 144, q4, 144);
    float both[512];
    vitna_to_f32(two, VITNA_DTYPE_Q4_K, both, 512);
    vitna_dequant_q4_k(q4, out);
    CHECK(memcmp(both, out, sizeof(out)) == 0 && memcmp(both + 256, out, sizeof(out)) == 0, "vitna_to_f32 widens block after block");

    /* A matrix in a block format multiplies as its widened float32 rows do,
     * bit for bit: the same products, added in the same order. */
    enum { ROWS = 3, COLS = 512 };
    const struct { vitna_dtype_t dt; const uint8_t* sample; size_t bb; } mv_cases[] = {
        { VITNA_DTYPE_Q2_K, q2, 84 },
        { VITNA_DTYPE_Q3_K, q3, 110 },
        { VITNA_DTYPE_Q4_K, q4, 144 },
        { VITNA_DTYPE_Q5_K, q5, 176 },
    };
    float wf[ROWS * COLS], x[COLS], y_block[ROWS], y_f32[ROWS];
    for (int i = 0; i < COLS; i++) x[i] = rnd_f(-1.0f, 1.0f);
    for (size_t mc = 0; mc < sizeof(mv_cases) / sizeof(mv_cases[0]); mc++) {
        const vitna_dtype_t dt = mv_cases[mc].dt;
        const size_t bb = mv_cases[mc].bb;
        uint8_t w[ROWS * 2 * 176];
        for (int r = 0; r < ROWS; r++) {
            for (int b = 0; b < 2; b++) {
                uint8_t* blk = w + (size_t)(r * 2 + b) * bb;
                memcpy(blk, mv_cases[mc].sample, bb);
                /* Perturb payload bytes while keeping float16 scale fields finite. */
                const size_t lo = (dt == VITNA_DTYPE_Q2_K) ? 16 : (dt == VITNA_DTYPE_Q3_K) ? 32 : 48;
                const size_t hi = (dt == VITNA_DTYPE_Q2_K) ? 80 : (dt == VITNA_DTYPE_Q3_K) ? 96 : bb;
                for (size_t i = lo; i < hi; i++) blk[i] = (uint8_t)rnd_u32();
            }
        }
        vitna_to_f32(w, dt, wf, ROWS * COLS);
        vitna_matvec(w, dt, x, y_block, ROWS, COLS);
        if (strcmp(vitna_matvec_path(), "neon") == 0) {
            vitna_matvec_scalar(wf, VITNA_DTYPE_F32, x, y_f32, ROWS, COLS);
        } else {
            vitna_matvec(wf, VITNA_DTYPE_F32, x, y_f32, ROWS, COLS);
        }
        CHECK(memcmp(y_block, y_f32, sizeof(y_f32)) == 0, "%s rows multiply as their widened float32 rows, bit for bit",
              vitna_dtype_name(dt));
        vitna_matvec_scalar(w, dt, x, y_block, ROWS, COLS);
        vitna_matvec_scalar(wf, VITNA_DTYPE_F32, x, y_f32, ROWS, COLS);
        CHECK(memcmp(y_block, y_f32, sizeof(y_f32)) == 0, "%s scalar matvec matches widened float32 too",
              vitna_dtype_name(dt));
    }
}

/* --- The vectorized widening, against the scalar one --- */

static void random_block(uint8_t* b, vitna_dtype_t dt) {
    const size_t n = vitna_dtype_block_bytes(dt);
    for (size_t i = 0; i < n; i++) b[i] = (uint8_t)rnd_u32();
    /* Scales that are float16 numbers of a plausible size, not NaNs or infinities. */
    const uint16_t scale = (uint16_t)(0x2000 + (rnd_u32() & 0x0FFF));
    if (dt == VITNA_DTYPE_Q8_0) put_u16(b, scale);
    if (dt == VITNA_DTYPE_Q2_K) { put_u16(b + 80, scale); put_u16(b + 82, (uint16_t)(scale - 0x400)); }
    if (dt == VITNA_DTYPE_Q3_K) put_u16(b + 108, scale);
    if (dt == VITNA_DTYPE_Q4_K || dt == VITNA_DTYPE_Q5_K) {
        put_u16(b, scale);
        put_u16(b + 2, (uint16_t)(scale - 0x400));
    }
    if (dt == VITNA_DTYPE_Q6_K) put_u16(b + 208, scale);
}

static void test_dequant_paths(void) {
    const vitna_dtype_t types[] = {
        VITNA_DTYPE_Q8_0, VITNA_DTYPE_Q2_K, VITNA_DTYPE_Q3_K,
        VITNA_DTYPE_Q4_K, VITNA_DTYPE_Q5_K, VITNA_DTYPE_Q6_K,
    };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        const vitna_dtype_t dt = types[t];
        const size_t be = vitna_dtype_block_elems(dt), bb = vitna_dtype_block_bytes(dt);
        uint8_t blocks[8 * 210];
        float fast[8 * 256], slow[8 * 256];
        int bad = 0;
        for (int round = 0; round < 50; round++) {
            for (int k = 0; k < 8; k++) random_block(blocks + k * bb, dt);
            vitna_dequant(blocks, dt, fast, 8 * be);
            for (int k = 0; k < 8; k++) {
                if (dt == VITNA_DTYPE_Q8_0) vitna_dequant_q8_0(blocks + k * bb, slow + k * be);
                if (dt == VITNA_DTYPE_Q2_K) vitna_dequant_q2_k(blocks + k * bb, slow + k * be);
                if (dt == VITNA_DTYPE_Q3_K) vitna_dequant_q3_k(blocks + k * bb, slow + k * be);
                if (dt == VITNA_DTYPE_Q4_K) vitna_dequant_q4_k(blocks + k * bb, slow + k * be);
                if (dt == VITNA_DTYPE_Q5_K) vitna_dequant_q5_k(blocks + k * bb, slow + k * be);
                if (dt == VITNA_DTYPE_Q6_K) vitna_dequant_q6_k(blocks + k * bb, slow + k * be);
            }
            bad += memcmp(fast, slow, 8 * be * sizeof(float)) != 0;
        }
        CHECK(bad == 0, "%s: vitna_dequant gives the scalar functions' bits (%d of 50 rounds differ)", vitna_dtype_name(dt), bad);
    }
}

/* --- exp and SiLU in exact arithmetic (exact.h) --- */

static void test_exact(void) {
    CHECK(vitna_exp_exact(0.0f) == 1.0f, "e^0 is 1");
    CHECK(isinf(vitna_exp_exact(100.0f)) && vitna_exp_exact(-100.0f) == 0.0f, "overflow and underflow");
    CHECK(isnan(vitna_exp_exact(NAN)), "NaN stays NaN");
    /* Within 3 units in the last place of exp evaluated in double, over its range. */
    int worst = 0;
    for (int i = 0; i <= 200000; i++) {
        const float x = -87.0f + 175.5f * (float)i / 200000.0f;
        const float got = vitna_exp_exact(x);
        const float want = (float)exp((double)x);
        int32_t gi, wi;
        memcpy(&gi, &got, 4);
        memcpy(&wi, &want, 4);
        const int ulps = abs(gi - wi);
        if (ulps > worst) worst = ulps;
    }
    CHECK(worst <= 3, "vitna_exp_exact is within 3 ulp of exp over [-87, 88.5] (worst %d)", worst);
    float g[4] = { -3.0f, -0.5f, 0.0f, 2.5f }, u[4] = { 1.0f, 2.0f, 3.0f, -1.0f }, out[4];
    vitna_silu_mul_exact(g, u, out, 4);
    bool ok = true;
    for (int i = 0; i < 4; i++) {
        const float d = 1.0f + vitna_exp_exact(-g[i]);
        ok = ok && out[i] == (g[i] / d) * u[i] && fabsf(out[i] - (float)(g[i] / (1.0 + exp(-(double)g[i])) * u[i])) < 1e-6f;
    }
    CHECK(ok, "silu(g) * u, as written, and close to the true value");
}

/* --- Products in the GPU's order (warp.h) --- */

static void test_warp(void) {
    /* The tree's shape, pinned by sums only it gives: lane 0's partial meets
     * lane 16's first, and lane 1's only at the last level. Each lane's
     * partial is its chunk's first weight, x being ones. */
    float row[256], ones[256], y;
    for (int i = 0; i < 256; i++) ones[i] = 1.0f;
    memset(row, 0, sizeof(row));
    row[0] = 1e8f; row[8 * 16] = -1e8f; row[8 * 1] = 1.0f;
    vitna_warp_matvec(row, VITNA_DTYPE_F32, 1, 256, ones, &y);
    CHECK(y == 1.0f, "lanes 0 and 16 cancel before lane 1 is added (got %g)", y);
    memset(row, 0, sizeof(row));
    row[0] = 1e8f; row[8 * 1] = -1e8f; row[8 * 16] = 1.0f;
    vitna_warp_matvec(row, VITNA_DTYPE_F32, 1, 256, ones, &y);
    CHECK(y == 0.0f, "lane 16's 1 is lost in lane 0's 1e8 before lane 1 cancels it (got %g)", y);

    /* The AVX2 path, where the CPU has it, against the scalar loop, bit for
     * bit, in every dtype the GPU computes with. */
    const vitna_dtype_t types[] = {
        VITNA_DTYPE_F32, VITNA_DTYPE_BF16, VITNA_DTYPE_Q8_0,
        VITNA_DTYPE_Q2_K, VITNA_DTYPE_Q3_K, VITNA_DTYPE_Q4_K, VITNA_DTYPE_Q5_K, VITNA_DTYPE_Q6_K,
    };
    enum { R = 6, C = 512 };
    float x[C], fast[R], slow[R];
    for (int i = 0; i < C; i++) x[i] = rnd_f(-2.0f, 2.0f);
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
        const vitna_dtype_t dt = types[t];
        const size_t rb = (size_t)vitna_row_bytes(dt, C);
        uint8_t* w = (uint8_t*)malloc(R * rb);
        if (vitna_dtype_is_block(dt)) {
            const size_t bb = vitna_dtype_block_bytes(dt);
            for (size_t k = 0; k < R * rb / bb; k++) random_block(w + k * bb, dt);
        } else if (dt == VITNA_DTYPE_F32) {
            for (size_t i = 0; i < (size_t)R * C; i++) ((float*)w)[i] = rnd_f(-1.0f, 1.0f);
        } else {
            for (size_t i = 0; i < (size_t)R * C; i++) ((uint16_t*)w)[i] = (uint16_t)(0x3C00 + (rnd_u32() & 0x3FF) - 0x200);
        }
        vitna_warp_matvec(w, dt, R, C, x, fast);
        vitna_warp_matvec_scalar(w, dt, R, C, x, slow);
        CHECK(memcmp(fast, slow, sizeof(fast)) == 0, "%s: the %s path sums as the scalar loop does, bit for bit", vitna_dtype_name(dt),
              vitna_warp_path(C));
        free(w);
    }
}

/* A matrix of rows x cols in dt, of random weights: random blocks for a block format, small values for the rest. */
static uint8_t* random_matrix(vitna_dtype_t dt, size_t rows, size_t cols) {
    const size_t bytes = rows * (size_t)vitna_row_bytes(dt, cols);
    uint8_t* w = (uint8_t*)malloc(bytes);
    if (!w) return NULL;
    if (vitna_dtype_is_block(dt)) {
        const size_t bb = vitna_dtype_block_bytes(dt);
        for (size_t k = 0; k < bytes / bb; k++) random_block(w + k * bb, dt);
    } else if (dt == VITNA_DTYPE_F32) {
        for (size_t i = 0; i < rows * cols; i++) ((float*)w)[i] = rnd_f(-0.1f, 0.1f);
    } else {
        for (size_t i = 0; i < rows * cols; i++) ((uint16_t*)w)[i] = (uint16_t)(0x2C00 + (rnd_u32() & 0x3FF) - 0x200);
    }
    return w;
}

/* --- A pool of threads (pool.h) --- */

typedef struct {
    int* ran;     /* times each task ran */
    size_t* by;   /* the worker that ran it */
} pool_probe_t;

static void pool_probe_task(void* arg, size_t i, size_t worker) {
    const pool_probe_t* p = (const pool_probe_t*)arg;
    p->ran[i]++;
    p->by[i] = worker;
}

static void test_pool(void) {
    enum { N = 1000 };
    static int ran[N];
    static size_t by[N];
    for (size_t threads = 1; threads <= 4; threads++) {
        vitna_pool_t* pool = vitna_pool_create(threads);
        CHECK(pool && vitna_pool_threads(pool) == threads, "a pool of %zu threads starts", threads);
        if (!pool) continue;
        bool once = true, named = true;
        for (int job = 0; job < 50; job++) {
            memset(ran, 0, sizeof(ran));
            const pool_probe_t p = { ran, by };
            const size_t n = (size_t)(job * 37 % N) + 1;
            vitna_pool_run(pool, n, pool_probe_task, (void*)&p);
            for (size_t i = 0; i < N; i++) once = once && ran[i] == (i < n ? 1 : 0);
            for (size_t i = 0; i < n; i++) named = named && by[i] < threads;
        }
        CHECK(once, "a pool of %zu threads runs every task of 50 jobs once, and none past a job's end", threads);
        CHECK(named, "a pool of %zu threads: each task ran on a worker the pool has", threads);
        vitna_pool_free(pool);
    }
    CHECK(vitna_pool_create(0) == NULL, "a pool of no threads is refused");
}

/* Several experts with their rows shared among threads, against each run
 * alone: the same bits, however the rows fall. intermediate is neither a
 * multiple of the rows a task takes nor of 256, so the last task of each
 * expert is short and the down projection takes the scalar loop while gate
 * and up take the AVX2 path, where the CPU has it. */
static void test_warp_experts(void) {
    enum { H = 512, I = 320, N = 3 };
    const vitna_dtype_t gu = VITNA_DTYPE_Q4_K, dn = VITNA_DTYPE_Q8_0;
    uint8_t *gate[N], *up[N], *down[N];
    static float xs[H], want[N][H], got[N][H], act[N * 2 * I], one[2 * I];
    for (int i = 0; i < H; i++) xs[i] = rnd_f(-2.0f, 2.0f);
    bool alone = true;
    for (int k = 0; k < N; k++) {
        gate[k] = random_matrix(gu, I, H);
        up[k] = random_matrix(gu, I, H);
        down[k] = random_matrix(dn, H, I);
        alone = alone && vitna_warp_expert(gate[k], up[k], down[k], gu, dn, H, I, xs, want[k], one);
    }
    CHECK(alone, "vitna_warp_expert runs each expert");
    for (size_t threads = 1; threads <= 3; threads += 2) {
        vitna_pool_t* pool = vitna_pool_create(threads);
        float* scratch = (float*)malloc(threads * vitna_warp_scratch_floats(H, I) * sizeof(float));
        vitna_warp_expert_t ex[N];
        for (int k = 0; k < N; k++) {
            ex[k].gate = gate[k];
            ex[k].up = up[k];
            ex[k].down = down[k];
            ex[k].y = got[k];
        }
        memset(got, 0xFF, sizeof(got));
        if (pool && scratch) vitna_warp_experts(pool, ex, N, gu, dn, H, I, xs, act, scratch);
        CHECK(pool && scratch && memcmp(got, want, sizeof(got)) == 0, "%d experts on %zu threads equal each run alone, bit for bit", N, threads);
        free(scratch);
        vitna_pool_free(pool);
    }
    for (int k = 0; k < N; k++) {
        free(gate[k]);
        free(up[k]);
        free(down[k]);
    }
}

/* --- GGUF (gguf.h) --- */

typedef struct {
    uint8_t* p;
    size_t n, cap;
} gbuf_t;

static void g_put(gbuf_t* b, const void* src, size_t n) {
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 64;
        b->p = (uint8_t*)realloc(b->p, b->cap);
    }
    memcpy(b->p + b->n, src, n);
    b->n += n;
}
static void g_u32(gbuf_t* b, uint32_t v) { uint8_t t[4]; for (int i = 0; i < 4; i++) t[i] = (uint8_t)(v >> (8 * i)); g_put(b, t, 4); }
static void g_u64(gbuf_t* b, uint64_t v) { uint8_t t[8]; for (int i = 0; i < 8; i++) t[i] = (uint8_t)(v >> (8 * i)); g_put(b, t, 8); }
static void g_str(gbuf_t* b, const char* s) { g_u64(b, strlen(s)); g_put(b, s, strlen(s)); }
static void g_kv_str(gbuf_t* b, const char* k, const char* v) { g_str(b, k); g_u32(b, 8); g_str(b, v); }
static void g_kv_u32(gbuf_t* b, const char* k, uint32_t v) { g_str(b, k); g_u32(b, 4); g_u32(b, v); }
static void g_tensor(gbuf_t* b, const char* name, uint32_t n_dims, const uint64_t* ne, uint32_t type, uint64_t offset) {
    g_str(b, name);
    g_u32(b, n_dims);
    for (uint32_t d = 0; d < n_dims; d++) g_u64(b, ne[d]);
    g_u32(b, type);
    g_u64(b, offset);
}

/* A small GGUF file: an embedding of 3 rows of Q8_0, a stack of 2 experts of
 * 2 rows each, and a norm in F32, each at a multiple of 32 in the data. The
 * first five arguments break it in one way each. */
static size_t build_gguf(gbuf_t* b, const char* arch, uint32_t version, const char* extra_name, uint32_t emb_type, uint64_t norm_offset) {
    b->n = 0;
    g_u32(b, 0x46554747u);
    g_u32(b, version);
    g_u64(b, extra_name ? 4 : 3);
    g_u64(b, 4);
    g_kv_str(b, "general.architecture", arch);
    g_kv_u32(b, "general.alignment", 32);
    char key[64];
    snprintf(key, sizeof(key), "%s.block_count", arch);
    g_kv_u32(b, key, 1);
    snprintf(key, sizeof(key), "%s.expert_count", arch);
    g_kv_u32(b, key, 2);
    const uint64_t emb[2] = { 32, 3 }, exps[3] = { 32, 2, 2 }, norm[1] = { 32 };
    g_tensor(b, "token_embd.weight", 2, emb, emb_type, 0);
    g_tensor(b, "blk.0.ffn_gate_exps.weight", 3, exps, 8, 128);
    g_tensor(b, "blk.0.attn_norm.weight", 1, norm, 0, norm_offset);
    if (extra_name) g_tensor(b, extra_name, 1, norm, 0, 288);
    while (b->n % 32) g_put(b, "", 1);
    const size_t data_start = b->n;
    uint8_t data[448];
    for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)(i * 7);
    g_put(b, data, sizeof(data));
    return data_start;
}

static void test_gguf(void) {
    const char* path = "vitna-unit-test.gguf";
    gbuf_t b = { NULL, 0, 0 };
    vitna_safetensors_t st;
    vitna_gguf_info_t info;
    char err[512];

    const size_t data_start = build_gguf(&b, "olmoe", 3, NULL, 8, 288);
    write_file(path, b.p, b.n);
    bool ok = vitna_gguf_open(path, &st, &info, err, sizeof(err));
    CHECK(ok, "a small GGUF file opens: %s", err);
    if (ok) {
        CHECK(strcmp(info.arch, "olmoe") == 0 && info.block_count == 1 && info.expert_count == 2 && info.alignment == 32,
              "its metadata is read");
        CHECK(st.tensor_count == 4 && info.file_tensors == 3, "a stack of 2 experts is listed as 2 tensors (%zu listed)", st.tensor_count);
        const vitna_tensor_desc_t* e = vitna_safetensors_find(&st, "model.embed_tokens.weight");
        CHECK(e && e->dtype == VITNA_DTYPE_Q8_0 && e->ndim == 2 && e->shape[0] == 3 && e->shape[1] == 32 &&
              e->data_ptr == (const uint8_t*)st.mmap.data + data_start, "token_embd is the embedding, rows then columns, in place");
        const vitna_tensor_desc_t* x1 = vitna_safetensors_find(&st, "model.layers.0.mlp.experts.1.gate_proj.weight");
        CHECK(x1 && x1->shape[0] == 2 && x1->shape[1] == 32 &&
              x1->data_ptr == (const uint8_t*)st.mmap.data + data_start + 128 + 2 * 34,
              "expert 1 is its slice of the stack");
        const vitna_tensor_desc_t* n = vitna_safetensors_find(&st, "model.layers.0.input_layernorm.weight");
        CHECK(n && n->dtype == VITNA_DTYPE_F32 && n->ndim == 1 && n->shape[0] == 32, "attn_norm is the input norm");
        vitna_safetensors_close(&st);
    }

    /* Shared expert tensor maps cleanly to its Hugging Face name. */
    build_gguf(&b, "olmoe", 3, "blk.0.ffn_gate_shexp.weight", 8, 288);
    write_file(path, b.p, b.n);
    ok = vitna_gguf_open(path, &st, &info, err, sizeof(err));
    CHECK(ok && vitna_safetensors_find(&st, "model.layers.0.mlp.shared_expert.gate_proj.weight") != NULL,
          "ffn_gate_shexp maps to mlp.shared_expert.gate_proj.weight: %s", err);
    if (ok) vitna_safetensors_close(&st);

    struct { const char* arch; uint32_t version; const char* extra; uint32_t emb_type; uint64_t norm_offset; const char* why; } bad[] = {
        { "llama", 3, NULL, 8, 288, "permuted" },
        { "olmoe", 1, NULL, 8, 288, "version" },
        { "olmoe", 3, "blk.0.unknown_custom_proj.weight", 8, 288, "knows where to put" },
        { "olmoe", 3, NULL, 2, 288, "Q4_0" },
        { "olmoe", 3, NULL, 8, 300, "alignment" },
        { "olmoe", 3, NULL, 8, 448, "outside the data section" },
        { "olmoe", 3, "blk.0.attn_norm.weight", 8, 288, "listed twice" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        build_gguf(&b, bad[i].arch, bad[i].version, bad[i].extra, bad[i].emb_type, bad[i].norm_offset);
        write_file(path, b.p, b.n);
        ok = vitna_gguf_open(path, &st, &info, err, sizeof(err));
        CHECK(!ok && strstr(err, bad[i].why) != NULL, "refused (%s): got \"%s\"", bad[i].why, ok ? "opened" : err);
        if (ok) vitna_safetensors_close(&st);
    }
    /* Cut short in the metadata, and not a GGUF file at all. */
    build_gguf(&b, "olmoe", 3, NULL, 8, 288);
    write_file(path, b.p, 100); /* inside the second metadata entry */
    ok = vitna_gguf_open(path, &st, &info, err, sizeof(err));
    CHECK(!ok && strstr(err, "runs past") != NULL, "a file cut short in its metadata is refused: got \"%s\"", ok ? "opened" : err);
    if (ok) vitna_safetensors_close(&st);
    write_file(path, "GGML not this", 13);
    ok = vitna_gguf_open(path, &st, &info, err, sizeof(err));
    CHECK(!ok && strstr(err, "not a GGUF") != NULL, "another file is refused: got \"%s\"", ok ? "opened" : err);
    if (ok) vitna_safetensors_close(&st);
    /* A GGUF file carrying Q2_K (10), Q3_K (11) and Q5_K (13) 256-column tensors opens cleanly. */
    {
        b.n = 0;
        g_u32(&b, 0x46554747u);
        g_u32(&b, 3);
        g_u64(&b, 3);
        g_u64(&b, 4);
        g_kv_str(&b, "general.architecture", "qwen3moe");
        g_kv_u32(&b, "general.alignment", 32);
        g_kv_u32(&b, "qwen3moe.block_count", 1);
        g_kv_u32(&b, "qwen3moe.expert_count", 2);
        const uint64_t qk[2] = { 256, 2 }, exps_q3[3] = { 256, 1, 2 }, out_q5[2] = { 256, 1 };
        /* Q2_K: 2*84=168 bytes (next 32-byte offset: 192). Q3_K: 2*110=220 bytes (next: 416). Q5_K: 176 bytes (end: 592). */
        g_tensor(&b, "token_embd.weight", 2, qk, 10, 0);
        g_tensor(&b, "blk.0.ffn_gate_exps.weight", 3, exps_q3, 11, 192);
        g_tensor(&b, "output.weight", 2, out_q5, 13, 416);
        while (b.n % 32) g_put(&b, "", 1);
        const size_t kdata_start = b.n;
        uint8_t kdata[608];
        memset(kdata, 0, sizeof(kdata));
        g_put(&b, kdata, sizeof(kdata));
        write_file(path, b.p, b.n);
        ok = vitna_gguf_open(path, &st, &info, err, sizeof(err));
        CHECK(ok, "a GGUF file with Q2_K, Q3_K and Q5_K tensors opens: %s", err);
        if (ok) {
            const vitna_tensor_desc_t* t2 = vitna_safetensors_find(&st, "model.embed_tokens.weight");
            const vitna_tensor_desc_t* t3 = vitna_safetensors_find(&st, "model.layers.0.mlp.experts.1.gate_proj.weight");
            const vitna_tensor_desc_t* t5 = vitna_safetensors_find(&st, "lm_head.weight");
            CHECK(t2 && t2->dtype == VITNA_DTYPE_Q2_K && t2->shape[0] == 2 && t2->shape[1] == 256 &&
                  t2->data_ptr == (const uint8_t*)st.mmap.data + kdata_start,
                  "Q2_K tensor maps with exact dtype and offset");
            CHECK(t3 && t3->dtype == VITNA_DTYPE_Q3_K && t3->shape[0] == 1 && t3->shape[1] == 256 &&
                  t3->data_ptr == (const uint8_t*)st.mmap.data + kdata_start + 192 + 110,
                  "Q3_K expert 1 slices at 110 bytes");
            CHECK(t5 && t5->dtype == VITNA_DTYPE_Q5_K && t5->shape[0] == 1 && t5->shape[1] == 256 &&
                  t5->data_ptr == (const uint8_t*)st.mmap.data + kdata_start + 416,
                  "Q5_K lm_head maps with exact dtype and offset");
            vitna_safetensors_close(&st);
        }
    }

    CHECK(vitna_gguf_path("a/b.GGUF") && !vitna_gguf_path("b.safetensors") && !vitna_gguf_path("gguf"), "a .gguf path is told apart");
    free(b.p);
    remove(path);
}

/* Helper to emit a GGUF file containing an arbitrary list of F32 tensors and
 * optional model + split metadata, for testing multi-shard split GGUFs. */
typedef struct {
    const char* name;
    uint32_t n_dims;
    uint64_t ne[3];
    const float* data;
} f32_tensor_spec_t;

static void write_f32_gguf(const char* path, const char* arch, uint32_t n_layers, uint32_t hidden, uint32_t inter,
                           uint32_t n_heads, uint32_t n_kv_heads, uint32_t n_experts, uint32_t n_used,
                           bool has_split, uint16_t split_no, uint16_t split_count, uint64_t split_tensors,
                           const f32_tensor_spec_t* specs, size_t n_specs) {
    gbuf_t b = { NULL, 0, 0 };
    uint64_t n_kv = 1; /* general.alignment */
    if (arch) n_kv += 9;
    if (has_split) n_kv += 3;
    g_u32(&b, 0x46554747u);
    g_u32(&b, 3);
    g_u64(&b, (uint64_t)n_specs);
    g_u64(&b, n_kv);
    g_kv_u32(&b, "general.alignment", 32);
    if (arch) {
        char key[96];
        g_kv_str(&b, "general.architecture", arch);
        snprintf(key, sizeof(key), "%s.block_count", arch); g_kv_u32(&b, key, n_layers);
        snprintf(key, sizeof(key), "%s.embedding_length", arch); g_kv_u32(&b, key, hidden);
        snprintf(key, sizeof(key), "%s.expert_feed_forward_length", arch); g_kv_u32(&b, key, inter);
        snprintf(key, sizeof(key), "%s.attention.head_count", arch); g_kv_u32(&b, key, n_heads);
        snprintf(key, sizeof(key), "%s.attention.head_count_kv", arch); g_kv_u32(&b, key, n_kv_heads);
        snprintf(key, sizeof(key), "%s.context_length", arch); g_kv_u32(&b, key, 64);
        snprintf(key, sizeof(key), "%s.expert_count", arch); g_kv_u32(&b, key, n_experts);
        snprintf(key, sizeof(key), "%s.expert_used_count", arch); g_kv_u32(&b, key, n_used);
    }
    if (has_split) {
        g_kv_u32(&b, "split.no", split_no);
        g_kv_u32(&b, "split.count", split_count);
        g_kv_u32(&b, "split.tensors.count", (uint32_t)split_tensors);
    }
    uint64_t off = 0;
    for (size_t i = 0; i < n_specs; i++) {
        g_tensor(&b, specs[i].name, specs[i].n_dims, specs[i].ne, 0 /* F32 */, off);
        uint64_t numel = 1;
        for (uint32_t d = 0; d < specs[i].n_dims; d++) numel *= specs[i].ne[d];
        uint64_t bytes = numel * 4;
        off += (bytes + 31) / 32 * 32;
    }
    while (b.n % 32) g_put(&b, "", 1);
    for (size_t i = 0; i < n_specs; i++) {
        uint64_t numel = 1;
        for (uint32_t d = 0; d < specs[i].n_dims; d++) numel *= specs[i].ne[d];
        uint64_t bytes = numel * 4;
        g_put(&b, specs[i].data, (size_t)bytes);
        uint64_t pad = ((bytes + 31) / 32 * 32) - bytes;
        for (uint64_t p = 0; p < pad; p++) g_put(&b, "", 1);
    }
    write_file(path, b.p, b.n);
    free(b.p);
}

static void test_gguf_split(void) {
    /* 1. Split path formatting and validation. */
    char out[256];
    CHECK(vitna_gguf_split_path("dir/qwen3-235b-00001-of-00004.gguf", 2, 4, out, sizeof(out)) &&
          strcmp(out, "dir/qwen3-235b-00003-of-00004.gguf") == 0,
          "vitna_gguf_split_path formats sibling shard path (got \"%s\")", out);
    CHECK(vitna_gguf_split_path("m-00002-of-00002.GGUF", 0, 2, out, sizeof(out)) &&
          strcmp(out, "m-00001-of-00002.GGUF") == 0,
          "vitna_gguf_split_path preserves .GGUF extension case");
    CHECK(!vitna_gguf_split_path("model.gguf", 0, 2, out, sizeof(out)), "plain .gguf path is not a split name");
    CHECK(!vitna_gguf_split_path("m-00001-of-00004.gguf", 0, 3, out, sizeof(out)), "count mismatch refused");
    CHECK(!vitna_gguf_split_path("m-00001-of-00002.gguf", 2, 2, out, sizeof(out)), "out-of-range shard index refused");

    /* 2. Build a tiny complete 2-layer OLMoE model (hidden=32, inter=32, 2 heads, 2 experts, 1 used, vocab=4). */
    const char* s1 = "vitna-split-test-00001-of-00002.gguf";
    const char* s2 = "vitna-split-test-00002-of-00002.gguf";
    const char* single = "vitna-split-single.gguf";
    const char* cfg_path = "config.json";
    /* Use current working dir for config.json only if not already present: write into a dedicated subdir instead. */
    const char* dir = "vitna-split-model-dir";
    char cfg_full[256];
    snprintf(cfg_full, sizeof(cfg_full), "%s/config.json", dir);
#if defined(_WIN32)
    _mkdir(dir);
#else
    mkdir(dir, 0755);
#endif
    const char* cfg_json =
        "{"
        "\"model_type\":\"olmoe\","
        "\"hidden_act\":\"silu\","
        "\"num_hidden_layers\":2,"
        "\"hidden_size\":32,"
        "\"intermediate_size\":32,"
        "\"num_attention_heads\":2,"
        "\"num_key_value_heads\":2,"
        "\"vocab_size\":4,"
        "\"max_position_embeddings\":64,"
        "\"rms_norm_eps\":1e-5,"
        "\"rope_theta\":10000.0,"
        "\"tie_word_embeddings\":false,"
        "\"num_experts\":2,"
        "\"num_experts_per_tok\":1"
        "}";
    write_file(cfg_full, cfg_json, strlen(cfg_json));
    (void)cfg_path;

    /* Deterministic weights for all 25 tensors (3 global + 11 per layer x 2 layers). */
    float embed[4 * 32], lm_head[4 * 32], out_norm[32];
    float q_w[2][32 * 32], k_w[2][32 * 32], v_w[2][32 * 32], o_w[2][32 * 32];
    float qn[2][32], kn[2][32], an[2][32], fn[2][32];
    float router[2][2 * 32];
    float egate[2][2 * 32 * 32], eup[2][2 * 32 * 32], edown[2][2 * 32 * 32];
    for (size_t i = 0; i < 4 * 32; i++) { embed[i] = rnd_f(-0.25f, 0.25f); lm_head[i] = rnd_f(-0.25f, 0.25f); }
    for (size_t i = 0; i < 32; i++) out_norm[i] = 1.0f;
    for (int l = 0; l < 2; l++) {
        for (size_t i = 0; i < 32; i++) { qn[l][i] = 1.0f; kn[l][i] = 1.0f; an[l][i] = 1.0f; fn[l][i] = 1.0f; }
        for (size_t i = 0; i < 32 * 32; i++) {
            q_w[l][i] = rnd_f(-0.15f, 0.15f);
            k_w[l][i] = rnd_f(-0.15f, 0.15f);
            v_w[l][i] = rnd_f(-0.15f, 0.15f);
            o_w[l][i] = rnd_f(-0.15f, 0.15f);
        }
        for (size_t i = 0; i < 2 * 32; i++) router[l][i] = rnd_f(-0.2f, 0.2f);
        for (size_t i = 0; i < 2 * 32 * 32; i++) {
            egate[l][i] = rnd_f(-0.15f, 0.15f);
            eup[l][i] = rnd_f(-0.15f, 0.15f);
            edown[l][i] = rnd_f(-0.15f, 0.15f);
        }
    }

    const f32_tensor_spec_t all[25] = {
        /* Shard 0: token_embd + layer 0 (12 tensors) */
        { "token_embd.weight", 2, { 32, 4, 0 }, embed },
        { "blk.0.attn_norm.weight", 1, { 32, 0, 0 }, an[0] },
        { "blk.0.attn_q.weight", 2, { 32, 32, 0 }, q_w[0] },
        { "blk.0.attn_k.weight", 2, { 32, 32, 0 }, k_w[0] },
        { "blk.0.attn_v.weight", 2, { 32, 32, 0 }, v_w[0] },
        { "blk.0.attn_output.weight", 2, { 32, 32, 0 }, o_w[0] },
        { "blk.0.attn_q_norm.weight", 1, { 32, 0, 0 }, qn[0] },
        { "blk.0.attn_k_norm.weight", 1, { 32, 0, 0 }, kn[0] },
        { "blk.0.ffn_norm.weight", 1, { 32, 0, 0 }, fn[0] },
        { "blk.0.ffn_gate_inp.weight", 2, { 32, 2, 0 }, router[0] },
        { "blk.0.ffn_gate_exps.weight", 3, { 32, 32, 2 }, egate[0] },
        { "blk.0.ffn_up_exps.weight", 3, { 32, 32, 2 }, eup[0] },
        { "blk.0.ffn_down_exps.weight", 3, { 32, 32, 2 }, edown[0] },
        /* Shard 1: layer 1 + output_norm + output (12 tensors) */
        { "blk.1.attn_norm.weight", 1, { 32, 0, 0 }, an[1] },
        { "blk.1.attn_q.weight", 2, { 32, 32, 0 }, q_w[1] },
        { "blk.1.attn_k.weight", 2, { 32, 32, 0 }, k_w[1] },
        { "blk.1.attn_v.weight", 2, { 32, 32, 0 }, v_w[1] },
        { "blk.1.attn_output.weight", 2, { 32, 32, 0 }, o_w[1] },
        { "blk.1.attn_q_norm.weight", 1, { 32, 0, 0 }, qn[1] },
        { "blk.1.attn_k_norm.weight", 1, { 32, 0, 0 }, kn[1] },
        { "blk.1.ffn_norm.weight", 1, { 32, 0, 0 }, fn[1] },
        { "blk.1.ffn_gate_inp.weight", 2, { 32, 2, 0 }, router[1] },
        { "blk.1.ffn_gate_exps.weight", 3, { 32, 32, 2 }, egate[1] },
        { "blk.1.ffn_up_exps.weight", 3, { 32, 32, 2 }, eup[1] },
        { "blk.1.ffn_down_exps.weight", 3, { 32, 32, 2 }, edown[1] },
    };
    /* Include output_norm and output in shard 1 too (27 tensors total: 13 in shard 0, 14 in shard 1). */
    f32_tensor_spec_t full[27];
    memcpy(full, all, sizeof(all));
    full[25] = (f32_tensor_spec_t){ "output_norm.weight", 1, { 32, 0, 0 }, out_norm };
    full[26] = (f32_tensor_spec_t){ "output.weight", 2, { 32, 4, 0 }, lm_head };

    write_f32_gguf(single, "olmoe", 2, 32, 32, 2, 2, 2, 1, false, 0, 0, 0, full, 27);
    write_f32_gguf(s1, "olmoe", 2, 32, 32, 2, 2, 2, 1, true, 0, 2, 27, full, 13);
    /* Shard 2 intentionally omits general.architecture, matching llama-gguf-split. */
    write_f32_gguf(s2, NULL, 0, 0, 0, 0, 0, 0, 0, true, 1, 2, 27, full + 13, 14);

    /* 3. End-to-end forward pass: single GGUF vs split (from shard 1, from shard 2, and with expert streaming). */
    char err[512];
    vitna_llama_t m_single, m_s1, m_s2, m_stream;
    const int32_t prompt[3] = { 0, 2, 1 };
    float log_single[4], log_s1[4], log_s2[4], log_stream[4];

    bool ok = vitna_llama_load_ex(&m_single, dir, single, 16, 1, err, sizeof(err));
    CHECK(ok, "single GGUF MoE loads: %s", err);
    if (ok) {
        for (int i = 0; i < 3; i++) ok = ok && vitna_llama_step(&m_single, 0, prompt[i], log_single);
        CHECK(ok, "single GGUF forward pass runs");
        vitna_llama_free(&m_single);
    }

    ok = vitna_llama_load_ex(&m_s1, dir, s1, 16, 1, err, sizeof(err));
    CHECK(ok && m_s1.n_shards == 2, "split GGUF loads from shard 1 (n_shards=%zu): %s", m_s1.n_shards, err);
    if (ok) {
        for (int i = 0; i < 3; i++) ok = ok && vitna_llama_step(&m_s1, 0, prompt[i], log_s1);
        CHECK(ok && memcmp(log_s1, log_single, sizeof(log_single)) == 0,
              "split GGUF (opened via shard 1) logits match single GGUF bit for bit");
        vitna_llama_free(&m_s1);
    }

    ok = vitna_llama_load_ex(&m_s2, dir, s2, 16, 1, err, sizeof(err));
    CHECK(ok && m_s2.n_shards == 2, "split GGUF loads from shard 2 (without arch in shard 2): %s", err);
    if (ok) {
        for (int i = 0; i < 3; i++) ok = ok && vitna_llama_step(&m_s2, 0, prompt[i], log_s2);
        CHECK(ok && memcmp(log_s2, log_single, sizeof(log_single)) == 0,
              "split GGUF (opened via shard 2) logits match single GGUF bit for bit");
        vitna_llama_free(&m_s2);
    }

    ok = vitna_llama_load_ex(&m_stream, dir, s1, 16, 1, err, sizeof(err));
    if (ok) {
        bool stream_ok = vitna_llama_stream_experts(&m_stream, 1024 * 1024, err, sizeof(err));
        CHECK(stream_ok, "expert streaming opens across both split GGUF shards: %s", err);
        if (stream_ok) {
            for (int i = 0; i < 3; i++) stream_ok = stream_ok && vitna_llama_step(&m_stream, 0, prompt[i], log_stream);
            CHECK(stream_ok && memcmp(log_stream, log_single, sizeof(log_single)) == 0,
                  "expert streaming over split GGUF shards matches single GGUF bit for bit");
        }
        vitna_llama_free(&m_stream);
    }

    /* 4. Fail-closed checks on malformed split sets. */
    vitna_safetensors_t* shards = NULL;
    char** paths = NULL;
    size_t n_shards = 0;
    vitna_gguf_info_t info;

    /* Wrong split.tensors.count refused. */
    write_f32_gguf(s2, NULL, 0, 0, 0, 0, 0, 0, 0, true, 1, 2, 99, full + 13, 14);
    ok = vitna_gguf_open_shards(s1, &shards, &paths, &n_shards, &info, err, sizeof(err));
    CHECK(!ok && strstr(err, "split.tensors.count") != NULL, "disagreeing split.tensors.count refused: \"%s\"", err);

    /* Duplicate tensor across shards refused. */
    f32_tensor_spec_t dup_s2[2] = { full[0], full[26] };
    write_f32_gguf(s1, "olmoe", 2, 32, 32, 2, 2, 2, 1, true, 0, 2, 15, full, 13);
    write_f32_gguf(s2, NULL, 0, 0, 0, 0, 0, 0, 0, true, 1, 2, 15, dup_s2, 2);
    ok = vitna_gguf_open_shards(s1, &shards, &paths, &n_shards, &info, err, sizeof(err));
    CHECK(!ok && strstr(err, "also appears") != NULL, "duplicate tensor across split shards refused: \"%s\"", err);

    /* Wrong split.no inside shard 2 refused. */
    write_f32_gguf(s1, "olmoe", 2, 32, 32, 2, 2, 2, 1, true, 0, 2, 27, full, 13);
    write_f32_gguf(s2, "olmoe", 2, 32, 32, 2, 2, 2, 1, true, 0, 2, 27, full + 13, 14);
    ok = vitna_gguf_open_shards(s1, &shards, &paths, &n_shards, &info, err, sizeof(err));
    CHECK(!ok && strstr(err, "expected split 1") != NULL, "mismatched split.no inside sibling refused: \"%s\"", err);

    /* Missing sibling shard refused cleanly. */
    remove(s2);
    ok = vitna_gguf_open_shards(s1, &shards, &paths, &n_shards, &info, err, sizeof(err));
    CHECK(!ok && strstr(err, s2) != NULL, "missing sibling shard refused naming it: \"%s\"", err);

    /* Cleanup temp files. */
    remove(s1);
    remove(single);
    remove(cfg_full);
#if defined(_WIN32)
    _rmdir(dir);
#else
    rmdir(dir);
#endif
}

static void test_gpu_plan(void) {
    int ids[VITNA_MAX_GPUS];
    size_t n = 0;
    char err[256];

    /* Device list parsing */
    CHECK(vitna_gpu_parse_device_list("0", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)) && n == 1 && ids[0] == 0,
          "parses single device id 0");
    CHECK(vitna_gpu_parse_device_list("cuda:0,1", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)) &&
          n == 2 && ids[0] == 0 && ids[1] == 1,
          "parses cuda:0,1");
    CHECK(vitna_gpu_parse_device_list("hip:2,0,1", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)) &&
          n == 3 && ids[0] == 2 && ids[1] == 0 && ids[2] == 1,
          "parses hip:2,0,1 preserving order");
    CHECK(!vitna_gpu_parse_device_list("", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)), "empty device list refused");
    CHECK(!vitna_gpu_parse_device_list("cuda:", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)), "empty after prefix refused");
    CHECK(!vitna_gpu_parse_device_list("0,0", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)), "duplicate device id refused");
    CHECK(!vitna_gpu_parse_device_list("-1", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)), "negative device id refused");
    CHECK(!vitna_gpu_parse_device_list("0,1,", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)), "trailing comma refused");
    CHECK(!vitna_gpu_parse_device_list("99", ids, VITNA_MAX_GPUS, &n, err, sizeof(err)), "id >= VITNA_MAX_GPUS refused");

    /* Ratio parsing */
    double ratios[4];
    CHECK(vitna_gpu_parse_ratios("1,3", 2, ratios, err, sizeof(err)) &&
          fabs(ratios[0] - 0.25) < 1e-9 && fabs(ratios[1] - 0.75) < 1e-9,
          "normalizes positive split ratios 1,3 to 0.25,0.75");
    CHECK(!vitna_gpu_parse_ratios("1,2,3", 2, ratios, err, sizeof(err)), "ratio count mismatch refused");
    CHECK(!vitna_gpu_parse_ratios("0,1", 2, ratios, err, sizeof(err)), "zero ratio refused");
    CHECK(!vitna_gpu_parse_ratios("-1,2", 2, ratios, err, sizeof(err)), "negative ratio refused");
    CHECK(!vitna_gpu_parse_ratios("nan,1", 2, ratios, err, sizeof(err)), "NaN ratio refused");

    /* Equal 2-GPU dense split (48 layers, 2x 16 GiB GPUs) */
    const size_t GiB = (size_t)1 << 30;
    const size_t MiB = (size_t)1 << 20;
    vitna_gpu_device_spec_t gpus2[2] = {
        { 0, "GPU 0", 16 * GiB, 15 * GiB },
        { 1, "GPU 1", 16 * GiB, 15 * GiB },
    };
    vitna_gpu_model_budget_t dense = {
        .n_layers = 48,
        .embed_bytes = 512 * MiB,
        .head_bytes = 512 * MiB,
        .layer_weights_bytes = 400 * MiB,
        .layer_kv_bytes = 64 * MiB,
        .expert_bytes_per_layer = 0,
        .reserve_bytes = 512 * MiB,
    };
    vitna_gpu_split_plan_t plan;
    CHECK(vitna_gpu_plan_split(gpus2, 2, &dense, NULL, &plan) && plan.fits && plan.n_shards == 2,
          "48-layer dense model fits across 2x 16 GiB GPUs: %s", plan.reason);
    CHECK(plan.shards[0].layer_begin == 0 && plan.shards[0].layer_end == 24 && plan.shards[0].holds_embed && !plan.shards[0].holds_head,
          "equal VRAM assigns layers 0..23 and embed to GPU 0");
    CHECK(plan.shards[1].layer_begin == 24 && plan.shards[1].layer_end == 48 && !plan.shards[1].holds_embed && plan.shards[1].holds_head,
          "equal VRAM assigns layers 24..47 and head to GPU 1");
    CHECK(vitna_gpu_layer_device(&plan, 0) == 0 && vitna_gpu_layer_device(&plan, 23) == 0 &&
          vitna_gpu_layer_device(&plan, 24) == 1 && vitna_gpu_layer_device(&plan, 47) == 1 &&
          vitna_gpu_layer_device(&plan, 48) == -1,
          "vitna_gpu_layer_device maps every layer to its owning GPU");

    /* Heterogeneous 2-GPU MoE split (8 GiB + 24 GiB, Qwen3-30B-A3B-like 48 layers) */
    vitna_gpu_device_spec_t het[2] = {
        { 0, "RTX 3070", 8 * GiB, 7 * GiB },
        { 1, "RX 7900 XTX", 24 * GiB, 23 * GiB },
    };
    vitna_gpu_model_budget_t moe = {
        .n_layers = 48,
        .embed_bytes = 400 * MiB,
        .head_bytes = 400 * MiB,
        .layer_weights_bytes = 40 * MiB,
        .layer_kv_bytes = 40 * MiB,
        .expert_bytes_per_layer = 380 * MiB,
        .reserve_bytes = 512 * MiB,
    };
    CHECK(vitna_gpu_plan_split(het, 2, &moe, NULL, &plan) && plan.fits && plan.n_shards == 2,
          "heterogeneous 8 GiB + 24 GiB MoE split succeeds: %s", plan.reason);
    const size_t n0 = plan.shards[0].layer_end - plan.shards[0].layer_begin;
    const size_t n1 = plan.shards[1].layer_end - plan.shards[1].layer_begin;
    CHECK(n0 + n1 == 48 && n1 > n0 * 2,
          "larger 24 GiB GPU takes more than 2x the layers of 8 GiB GPU (%zu vs %zu)", n1, n0);
    CHECK(plan.shards[0].expert_cache_bytes > 0 && plan.shards[1].expert_cache_bytes > plan.shards[0].expert_cache_bytes,
          "each MoE shard receives remaining VRAM as its expert cache");
    char summary[512];
    vitna_gpu_plan_format(&plan, summary, sizeof(summary));
    CHECK(strstr(summary, "gpu 0: layers 0..") != NULL && strstr(summary, "expert cache") != NULL,
          "vitna_gpu_plan_format describes both shards and expert caches: \"%s\"", summary);

    /* Explicit ratio split overrides VRAM weighting (fits on MoE; overflows GPU 1 on tight dense) */
    const double custom[2] = { 0.25, 0.75 };
    CHECK(vitna_gpu_plan_split(gpus2, 2, &moe, custom, &plan) && plan.fits &&
          plan.shards[0].layer_end == 12 && plan.shards[1].layer_begin == 12 && plan.shards[1].layer_end == 48,
          "explicit 0.25/0.75 ratio splits 48 layers as 12 + 36");
    CHECK(!vitna_gpu_plan_split(gpus2, 2, &dense, custom, &plan) && !plan.fits && strstr(plan.reason, "GPU 1 short") != NULL,
          "unbalanced 0.25/0.75 ratio overflowing GPU 1 fails closed: \"%s\"", plan.reason);

    /* Dense model exceeding combined VRAM fails closed naming shortfall */
    vitna_gpu_model_budget_t huge = dense;
    huge.layer_weights_bytes = 1024 * MiB; /* 48 GiB weights across 30 GiB free */
    CHECK(!vitna_gpu_plan_split(gpus2, 2, &huge, NULL, &plan) && !plan.fits && strstr(plan.reason, "short by") != NULL,
          "oversized dense model fails closed naming MiB shortfall: \"%s\"", plan.reason);
}

#ifdef _WIN32
#include <direct.h>
#define TEST_MKDIR(p) _mkdir(p)
#define TEST_RMDIR(p) _rmdir(p)
#else
#include <sys/stat.h>
#include <unistd.h>
#define TEST_MKDIR(p) mkdir((p), 0700)
#define TEST_RMDIR(p) rmdir(p)
#endif

static bool test_sink_write(void* ctx, const void* data, size_t len) {
    vitna_strbuf_t* sb = (vitna_strbuf_t*)ctx;
    vitna_sb_append(sb, (const char*)data, len);
    return sb->ok;
}

static void test_checkpoint_attestation(void) {
    char hex[65], err[512];

    /* 1. Single-file GGUF SHA-256 matches independent reference digest. */
    const char* single_path = "vitna_ckpt_single_test.gguf";
    write_file(single_path, "expected-gguf-payload", 21);
    bool ok = vitna_checkpoint_sha256(single_path, hex, err, sizeof(err));
    CHECK(ok && strcmp(hex, "0eb9b673e1fa8f8abe1e1a378fd84e5886fd0d7bce7176dab0e928bfce8a7ae1") == 0,
          "single-file checkpoint sha256 matches reference: got %s (%s)", ok ? hex : "(fail)", err);
    remove(single_path);

    /* 2. Multi-shard directory manifest SHA-256 (sorted ASCII, ignores README.txt). */
    const char* dir_path = "vitna_ckpt_dir_test";
    const char* f_cfg = "vitna_ckpt_dir_test/config.json";
    const char* f_s1 = "vitna_ckpt_dir_test/model-00001-of-00002.gguf";
    const char* f_s2 = "vitna_ckpt_dir_test/model-00002-of-00002.gguf";
    const char* f_ign = "vitna_ckpt_dir_test/README.txt";
    TEST_MKDIR(dir_path);
    write_file(f_s2, "GGUF-shard-two-bytes", 20);
    write_file(f_cfg, "{\"model_type\":\"qwen3\"}", 22);
    write_file(f_s1, "GGUF-shard-one-bytes", 20);
    write_file(f_ign, "ignored readme file", 19);

    ok = vitna_checkpoint_sha256(dir_path, hex, err, sizeof(err));
    CHECK(ok && strcmp(hex, "74ccf259c3cbe8bd688ae29a61c9784b13f4987377389b24684b12f7f232a01d") == 0,
          "directory manifest checkpoint sha256 matches reference: got %s (%s)", ok ? hex : "(fail)", err);

    remove(f_cfg);
    remove(f_s1);
    remove(f_s2);
    remove(f_ign);

    /* 3. Empty directory fails closed. */
    ok = vitna_checkpoint_sha256(dir_path, hex, err, sizeof(err));
    CHECK(!ok && strstr(err, "no recognized model artifacts") != NULL,
          "empty checkpoint directory fails closed: %s", err);
    TEST_RMDIR(dir_path);

    /* 4. API setter validation, uppercase normalization, and /health advertisement. */
    vitna_encoder_t enc;
    memset(&enc, 0, sizeof(enc));
    enc.cfg.hidden = 384;
    enc.cfg.max_tokens = 512;
    enc.cfg.normalize = true;
    enc.threads = 2;

    vitna_api_t* api = vitna_api_create_encoder(&enc, NULL, "test-embed");
    CHECK(api != NULL, "create encoder api for health attestation check");
    if (api) {
        CHECK(vitna_api_checkpoint_sha256(api) == NULL, "checkpoint_sha256 starts unset");
        CHECK(!vitna_api_set_checkpoint_sha256(api, "too-short"), "short hex is rejected");
        CHECK(!vitna_api_set_checkpoint_sha256(api, "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"),
              "non-hex 64-char string is rejected");

        /* Unset: /health omits checkpoint_sha256. */
        vitna_strbuf_t resp;
        vitna_sb_init(&resp);
        vitna_sink_t sink = { test_sink_write, &resp, false };
        vitna_api_handle(api, "GET", "/health", "", 0, &sink);
        CHECK(strstr(resp.data, "\"checkpoint_sha256\"") == NULL, "/health omits checkpoint_sha256 when unset");
        vitna_sb_free(&resp);

        /* Uppercase valid 64-char hex is normalized to lowercase and advertised on /health. */
        const char* upper = "0EB9B673E1FA8F8ABE1E1A378FD84E5886FD0D7BCE7176DAB0E928BFCE8A7AE1";
        const char* lower = "0eb9b673e1fa8f8abe1e1a378fd84e5886fd0d7bce7176dab0e928bfce8a7ae1";
        CHECK(vitna_api_set_checkpoint_sha256(api, upper), "valid 64-char hex accepted");
        CHECK(strcmp(vitna_api_checkpoint_sha256(api), lower) == 0, "uppercase hex normalized to lowercase");

        vitna_sb_init(&resp);
        vitna_sink_t sink2 = { test_sink_write, &resp, false };
        vitna_api_handle(api, "GET", "/health", "", 0, &sink2);
        CHECK(strstr(resp.data, "\"checkpoint_sha256\":\"0eb9b673e1fa8f8abe1e1a378fd84e5886fd0d7bce7176dab0e928bfce8a7ae1\"") != NULL,
              "/health advertises checkpoint_sha256 when configured");
        vitna_sb_free(&resp);

        /* Clearing works cleanly. */
        CHECK(vitna_api_set_checkpoint_sha256(api, NULL) && vitna_api_checkpoint_sha256(api) == NULL,
              "NULL clears checkpoint_sha256");
        vitna_api_free(api);
    }
}

static bool jschema_accepts_full(const char* schema_json, const char* candidate, bool* out_complete, bool* out_can_end) {
    char err[256];
    vitna_json_doc_t* doc = vitna_json_parse(schema_json, strlen(schema_json), err, sizeof(err));
    if (!doc) return false;
    vitna_jschema_t* s = vitna_jschema_compile(vitna_json_root(doc), err, sizeof(err));
    vitna_json_free(doc);
    if (!s) return false;
    vitna_jschema_state_t st;
    vitna_jschema_init(s, &st);
    bool ok = vitna_jschema_feed(s, &st, (const unsigned char*)candidate, strlen(candidate));
    if (out_complete) *out_complete = ok && vitna_jschema_complete(s, &st);
    if (out_can_end) *out_can_end = ok && vitna_jschema_can_end(s, &st);
    vitna_jschema_free(s);
    return ok;
}

static bool jschema_compiles(const char* schema_json, char* err, size_t err_len) {
    vitna_json_doc_t* doc = vitna_json_parse(schema_json, strlen(schema_json), err, err_len);
    if (!doc) return false;
    vitna_jschema_t* s = vitna_jschema_compile(vitna_json_root(doc), err, err_len);
    vitna_json_free(doc);
    if (!s) return false;
    vitna_jschema_free(s);
    return true;
}

static void test_jsonschema(void) {
    char err[256];
    bool comp = false, can_end = false;

    /* 1. Strict object with required keys, additionalProperties: false, nested array, enum, integer. */
    const char* user_schema =
        "{"
        "\"type\":\"object\","
        "\"properties\":{"
          "\"name\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":10},"
          "\"age\":{\"type\":\"integer\"},"
          "\"role\":{\"enum\":[\"admin\",\"user\"]},"
          "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"minItems\":1,\"maxItems\":2}"
        "},"
        "\"required\":[\"name\",\"age\",\"role\"],"
        "\"additionalProperties\":false"
        "}";
    CHECK(jschema_accepts_full(user_schema, "{\"name\":\"Ada\",\"age\":36,\"role\":\"admin\",\"tags\":[\"math\"]}", &comp, &can_end) && comp && can_end,
          "jsonschema accepts valid strict object");
    CHECK(jschema_accepts_full(user_schema, "{\"role\":\"user\",\"age\":-1,\"name\":\"B\"}", &comp, &can_end) && comp,
          "jsonschema accepts required keys in any order with optional omitted");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"Ada\",\"age\":36}", &comp, &can_end),
          "jsonschema rejects object missing required key");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"Ada\",\"age\":36,\"role\":\"admin\",\"extra\":1}", &comp, &can_end),
          "jsonschema rejects undeclared key when additionalProperties is false");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"Ada\",\"name\":\"Bob\",\"age\":36,\"role\":\"admin\"}", &comp, &can_end),
          "jsonschema rejects duplicate declared key");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"\",\"age\":36,\"role\":\"admin\"}", &comp, &can_end),
          "jsonschema enforces string minLength");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"01234567890\",\"age\":36,\"role\":\"admin\"}", &comp, &can_end),
          "jsonschema enforces string maxLength");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"Ada\",\"age\":36.5,\"role\":\"admin\"}", &comp, &can_end),
          "jsonschema forbids decimal point for integer type");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"Ada\",\"age\":36,\"role\":\"guest\"}", &comp, &can_end),
          "jsonschema rejects value outside enum");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"Ada\",\"age\":36,\"role\":\"admin\",\"tags\":[]}", &comp, &can_end),
          "jsonschema enforces array minItems");
    CHECK(!jschema_accepts_full(user_schema, "{\"name\":\"Ada\",\"age\":36,\"role\":\"admin\",\"tags\":[\"a\",\"b\",\"c\"]}", &comp, &can_end),
          "jsonschema enforces array maxItems");

    /* 2. Prefix-overlapping numeric enum ([1, 10]) and top-level integer can_end. */
    const char* num_enum = "{\"enum\":[1,10]}";
    CHECK(jschema_accepts_full(num_enum, "1", &comp, &can_end) && !comp && can_end,
          "jsonschema prefix-overlapping enum [1,10] marks '1' as can_end without premature stop");
    CHECK(jschema_accepts_full(num_enum, "10", &comp, &can_end) && comp && can_end,
          "jsonschema prefix-overlapping enum [1,10] completes on '10'");
    CHECK(!jschema_accepts_full(num_enum, "12", &comp, &can_end),
          "jsonschema rejects '12' for enum [1,10]");
    CHECK(jschema_accepts_full("{\"type\":\"object\",\"properties\":{\"x\":{\"enum\":[1,10]}},\"required\":[\"x\"]}", "{\"x\":1}", &comp, &can_end) && comp,
          "jsonschema closes object immediately after prefix enum value '1'");

    /* 3. Recursive $ref + nullable anyOf (Pydantic/Zod style). */
    const char* node_schema =
        "{"
        "\"$defs\":{"
          "\"Node\":{"
            "\"type\":\"object\","
            "\"properties\":{"
              "\"val\":{\"type\":\"integer\"},"
              "\"next\":{\"anyOf\":[{\"$ref\":\"#/$defs/Node\"},{\"type\":\"null\"}]}"
            "},"
            "\"required\":[\"val\",\"next\"],"
            "\"additionalProperties\":false"
          "}"
        "},"
        "\"$ref\":\"#/$defs/Node\""
        "}";
    CHECK(jschema_accepts_full(node_schema, "{\"val\":1,\"next\":{\"val\":2,\"next\":null}}", &comp, &can_end) && comp,
          "jsonschema handles recursive $ref and nullable anyOf");
    CHECK(!jschema_accepts_full(node_schema, "{\"val\":1,\"next\":\"nope\"}", &comp, &can_end),
          "jsonschema rejects invalid branch in nullable anyOf");

    /* 4. maxProperties + required deadlock prevention. */
    const char* maxp_schema = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"],\"maxProperties\":1}";
    CHECK(jschema_accepts_full(maxp_schema, "{\"a\":7}", &comp, &can_end) && comp,
          "jsonschema accepts required property under maxProperties=1");
    CHECK(!jschema_accepts_full(maxp_schema, "{\"b\":7}", &comp, &can_end),
          "jsonschema forbids non-required key when remaining maxProperties slots equal unseen required count");

    /* 5. Fail-closed validation of unsupported or unsatisfiable schemas. */
    CHECK(!jschema_compiles("{\"type\":\"string\",\"pattern\":\"^[a-z]+$\"}", err, sizeof(err)) && strstr(err, "pattern") != NULL,
          "jsonschema fails closed on unsupported keyword pattern: %s", err);
    CHECK(!jschema_compiles("{\"type\":\"integer\",\"minimum\":5}", err, sizeof(err)) && strstr(err, "minimum") != NULL,
          "jsonschema fails closed on unsupported keyword minimum: %s", err);
    CHECK(!jschema_compiles("{\"anyOf\":[{\"type\":\"object\"},{\"type\":\"object\"}]}", err, sizeof(err)),
          "jsonschema fails closed on overlapping anyOf branches");
    CHECK(!jschema_compiles("{\"$defs\":{\"A\":{\"$ref\":\"#/$defs/A\"}},\"$ref\":\"#/$defs/A\"}", err, sizeof(err)),
          "jsonschema fails closed on direct cyclic $ref");
    CHECK(!jschema_compiles("{\"type\":\"array\",\"minItems\":3,\"maxItems\":1}", err, sizeof(err)),
          "jsonschema fails closed on minItems > maxItems");
    CHECK(!jschema_compiles("{\"type\":\"object\",\"required\":[\"x\"],\"additionalProperties\":false}", err, sizeof(err)),
          "jsonschema fails closed when required key is disallowed by additionalProperties: false");
}

static void test_kv_cache(void) {
    vitna_paged_kv_cache_t cache;
    /* Intentionally dirty stack memory to verify init zeroes everything. */
    memset(&cache, 0xA5, sizeof(cache));
    /* 4 layers, 2 kv heads, head_dim 4, 48 tokens/layer -> 3 blocks/layer -> 12 total blocks. */
    CHECK(vitna_kv_cache_init(&cache, 4, 2, 4, 48), "kv_cache init succeeds");
    CHECK(cache.total_blocks == 12 && cache.free_blocks == 12 && cache.max_blocks_per_layer == 3,
          "kv_cache sizes physical block pool across all layers (%zu total, %zu/layer)", cache.total_blocks, cache.max_blocks_per_layer);

    /* Allocate block 0 across all 4 layers (4 blocks), pin it as prefix 0x1234. */
    for (size_t l = 0; l < 4; l++) {
        vitna_kv_block_t* b = vitna_kv_cache_get_or_alloc(&cache, l, 0);
        CHECK(b != NULL, "kv_cache allocates layer %zu pos 0", l);
        if (b) b->key_data[0] = (float)(l + 1);
    }
    CHECK(cache.free_blocks == 8, "kv_cache tracks free_blocks accurately (%zu)", cache.free_blocks);
    CHECK(vitna_kv_cache_pin_prefix(&cache, 0x1234ULL, 16), "kv_cache pins prefix across all layers");

    /* Allocate blocks 1 and 2 across all 4 layers (fills remaining 8 blocks). */
    for (size_t l = 0; l < 4; l++) {
        CHECK(vitna_kv_cache_get_or_alloc(&cache, l, 16) != NULL, "kv_cache allocates block 1 layer %zu", l);
        CHECK(vitna_kv_cache_get_or_alloc(&cache, l, 32) != NULL, "kv_cache allocates block 2 layer %zu", l);
    }
    CHECK(cache.free_blocks == 0, "kv_cache pool fully occupied");

    /* Touch block 1 of layer 0 so block 2 of layer 0 becomes strictly older than block 1 of layer 0. */
    vitna_kv_block_t* b1_l0 = vitna_kv_cache_get_or_alloc(&cache, 0, 16);
    uint32_t oldest_id = cache.layer_block_tables[0][2];
    /* Make every other unpinned block newer than oldest_id. */
    for (size_t l = 0; l < 4; l++) {
        for (size_t b = 1; b < 3; b++) {
            if (l == 0 && b == 2) continue;
            vitna_kv_cache_get_or_alloc(&cache, l, b * 16);
        }
    }
    (void)b1_l0;
    CHECK(vitna_kv_cache_evict_lru(&cache, 1), "kv_cache LRU eviction succeeds");
    CHECK(cache.free_blocks == 1 && cache.block_pool[oldest_id].num_tokens == 0 &&
          cache.layer_block_tables[0][2] == UINT32_MAX,
          "kv_cache LRU evicts least-recently-used unpinned block and unbinds table");

    /* Pinned prefix still matches and restores block 0. */
    size_t matched = 0;
    CHECK(vitna_kv_cache_match_prefix(&cache, 0x1234ULL, &matched) && matched == 16,
          "kv_cache matches pinned prefix after eviction");
    CHECK(vitna_kv_cache_get_or_alloc(&cache, 0, 999) == NULL,
          "kv_cache bounds-checks out-of-range token_pos");
    vitna_kv_cache_free(&cache);
    CHECK(cache.block_pool == NULL && cache.num_pinned_prefixes == 0, "kv_cache_free cleans up completely");
}

static void test_radix_kv(void) {
    vitna_radix_tree_t tree;
    CHECK(vitna_radix_tree_init(&tree), "radix tree init succeeds");

    /* 1. Edge splitting on partial prefix overlap and accurate partial-edge block matching. */
    const uint32_t seq_a[4] = { 10, 20, 30, 40 };
    const uint32_t blk_a[4] = { 100, 101, 102, 103 };
    const uint32_t seq_b[4] = { 10, 20, 50, 60 };
    const uint32_t blk_b[4] = { 100, 101, 202, 203 };

    vitna_radix_node_t* na = vitna_radix_tree_insert(&tree, tree.root, seq_a, 4, blk_a, 4);
    CHECK(na != NULL && tree.total_nodes == 2 && tree.total_tokens_cached == 4,
          "radix insert first sequence creates 1 child node");

    /* Partial edge match BEFORE split: [10, 20, 99] must match 2 tokens and ONLY copy 2 blocks. */
    const uint32_t probe[3] = { 10, 20, 99 };
    uint32_t out_blks[4] = { 999, 999, 999, 999 };
    vitna_radix_node_t* mnode = NULL;
    size_t m = vitna_radix_tree_match(&tree, probe, 3, out_blks, 4, &mnode);
    CHECK(m == 2 && out_blks[0] == 100 && out_blks[1] == 101 && out_blks[2] == 999,
          "radix partial edge match returns 2 tokens and copies only 2 blocks (got m=%zu, blk2=%u)", m, out_blks[2]);

    /* Insert overlapping seq_b: must split [10,20,30,40] into [10,20] -> {[30,40], [50,60]}. */
    vitna_radix_node_t* nb = vitna_radix_tree_insert(&tree, tree.root, seq_b, 4, blk_b, 4);
    CHECK(nb != NULL && tree.root->num_children == 1 && tree.total_nodes == 4 && tree.total_tokens_cached == 6,
          "radix insert splits overlapping edge instead of duplicating sibling (children=%zu, nodes=%zu, toks=%zu)",
          tree.root->num_children, tree.total_nodes, tree.total_tokens_cached);

    memset(out_blks, 0, sizeof(out_blks));
    m = vitna_radix_tree_match(&tree, seq_b, 4, out_blks, 4, &mnode);
    CHECK(m == 4 && out_blks[0] == 100 && out_blks[1] == 101 && out_blks[2] == 202 && out_blks[3] == 203,
          "radix match after split returns all 4 tokens and exact split block IDs");

    /* Decref prunes leaves and then empty ancestor automatically. */
    vitna_radix_node_decref(&tree, na);
    CHECK(tree.total_nodes == 3 && tree.total_tokens_cached == 4,
          "radix decref prunes zero-ref leaf (nodes=%zu, toks=%zu)", tree.total_nodes, tree.total_tokens_cached);
    vitna_radix_node_decref(&tree, nb);
    CHECK(tree.total_nodes == 1 && tree.total_tokens_cached == 0 && tree.root->num_children == 0,
          "radix decref prunes chain back to empty root (nodes=%zu, toks=%zu)", tree.total_nodes, tree.total_tokens_cached);

    /* 2. Sequence-level prefix ownership and handoff when one sequence detaches. */
    const int32_t s0[5] = { 1, 2, 3, 4, 5 };
    const int32_t s1[5] = { 1, 2, 3, 8, 9 };
    const int32_t q2[5] = { 1, 2, 3, 7, 7 };
    vitna_radix_node_t* n0 = vitna_radix_tree_attach_seq(&tree, s0, 5, 0);
    vitna_radix_node_t* n1 = vitna_radix_tree_attach_seq(&tree, s1, 5, 1);
    uint32_t src = UINT32_MAX;
    size_t ml = vitna_radix_tree_match_seq(&tree, q2, 5, 2, &src);
    CHECK(ml == 3 && (src == 0 || src == 1), "radix match_seq finds shared 3-token prefix on active sequence");

    /* Detach sequence 1; shared prefix [1,2,3] must cleanly hand off ownership to sequence 0. */
    vitna_radix_tree_detach_seq(&tree, n1, 1);
    src = UINT32_MAX;
    ml = vitna_radix_tree_match_seq(&tree, q2, 5, 2, &src);
    CHECK(ml == 3 && src == 0, "radix match_seq hands off prefix ownership to remaining seq 0 (got src=%u)", src);

    vitna_radix_tree_detach_seq(&tree, n0, 0);
    CHECK(tree.total_nodes == 1 && tree.total_tokens_cached == 0, "radix detach_seq cleans up entire tree");
    vitna_radix_tree_free(&tree);
}

int main(void) {
    test_quant();
    test_dequant_paths();
    test_exact();
    test_warp();
    test_pool();
    test_warp_experts();
    test_gguf();
    test_gguf_split();
    test_gpu_plan();
    test_expert_stream();
    test_api_helpers();
    test_checkpoint_attestation();
    test_jsonpfx();
    test_jsonschema();
    test_kv_cache();
    test_radix_kv();
    test_json();
    test_py_json();
    test_reply_parser();
    test_convert();
    test_safetensors();
    test_unicode();
    test_nfc();
    test_tokenizer();
    test_tokenizer_nfc();
    test_wordpiece();
    test_unigram();
    test_conversions();
    test_matvec();
    test_matvec_pool();
    test_matvec_fast();
    test_route_softmax_exact();
    test_rope();
    test_rmsnorm_and_swiglu();
    test_quantized_gemv();
    test_sha256();
    test_clock();
    test_sampler();
    test_sampler_matches_reference();
    printf("%d checks, %d failed (matvec path: %s, Unicode %s)\n", g_checks, g_failures, vitna_matvec_path(), vitna_uni_version());
    return g_failures == 0 ? 0 : 1;
}
