/* server_tool_schema.c — 机械拆分自 ds4_server.c (1093-1510 行): 工具 schema 归一化与属性序。 */

#include "server_internal.h"

static bool parse_function_call(const char **p, tool_call *tc) {
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) goto bad;
        json_ws(p);
        if (**p != ':') {
            free(key);
            goto bad;
        }
        (*p)++;
        if (!strcmp(key, "name")) {
            free(tc->name);
            if (!json_string(p, &tc->name)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "arguments")) {
            free(tc->arguments);
            json_ws(p);
            if (**p == '"') {
                if (!json_string(p, &tc->arguments)) {
                    free(key);
                    goto bad;
                }
            } else if (!json_raw_value(p, &tc->arguments)) {
                free(key);
                goto bad;
            }
        } else if (!json_skip_value(p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') goto bad;
    (*p)++;
    return true;
bad:
    return false;
}

bool parse_tool_calls_value(const char **p, tool_calls *calls) {
    json_ws(p);
    if (json_lit(p, "null")) return true;
    if (**p != '[') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p != '{') return false;
        (*p)++;
        tool_call tc = {0};
        json_ws(p);
        while (**p && **p != '}') {
            char *key = NULL;
            if (!json_string(p, &key)) goto bad;
            json_ws(p);
            if (**p != ':') {
                free(key);
                goto bad;
            }
            (*p)++;
            if (!strcmp(key, "id")) {
                free(tc.id);
                if (!json_string(p, &tc.id)) {
                    free(key);
                    goto bad;
                }
            } else if (!strcmp(key, "function")) {
                if (!parse_function_call(p, &tc)) {
                    free(key);
                    goto bad;
                }
            } else if (!json_skip_value(p)) {
                free(key);
                goto bad;
            }
            free(key);
            json_ws(p);
            if (**p == ',') (*p)++;
            json_ws(p);
        }
        if (**p != '}') goto bad;
        (*p)++;
        if (tc.name && tc.arguments) {
            tool_calls_push(calls, tc);
            memset(&tc, 0, sizeof(tc));
        }
        tool_call_free(&tc);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
        continue;
bad:
        tool_call_free(&tc);
        return false;
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

void append_raw_json_line(buf *b, const char *json) {
    if (!json || !json[0]) return;
    if (b->len) ds4_buf_putc(b, '\n');
    ds4_buf_puts(b, json);
}

char *openai_function_schema_from_tool(const char *raw) {
    const char *p = raw;
    json_ws(&p);
    if (*p != '{') return NULL;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        char *value = NULL;
        if (!json_string(&p, &key)) return NULL;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            return NULL;
        }
        p++;
        if (!strcmp(key, "function")) {
            free(key);
            if (!json_raw_value(&p, &value)) return NULL;
            return value;
        }
        free(key);
        if (!json_skip_value(&p)) return NULL;
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    return NULL;
}

char *responses_special_schema_from_tool(const char *raw) {
    const char *p = raw;
    json_ws(&p);
    if (*p != '{') return NULL;
    p++;

    char *type = NULL;
    char *description = NULL;
    char *parameters = NULL;
    char *out = NULL;

    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto done;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto done;
        }
        p++;
        if (!strcmp(key, "type")) {
            free(type);
            if (!json_string(&p, &type)) {
                free(key);
                goto done;
            }
        } else if (!strcmp(key, "description")) {
            free(description);
            if (!json_string(&p, &description)) {
                free(key);
                goto done;
            }
        } else if (!strcmp(key, "parameters")) {
            free(parameters);
            if (!json_raw_value(&p, &parameters)) {
                free(key);
                goto done;
            }
        } else if (!json_skip_value(&p)) {
            free(key);
            goto done;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }

    if (type && !strcmp(type, "tool_search")) {
        buf b = {0};
        ds4_buf_puts(&b, "{\"name\":\"tool_search\",\"description\":");
        json_escape(&b, description ? description : "Search available tools.");
        ds4_buf_puts(&b, ",\"parameters\":");
        ds4_buf_puts(&b, parameters ? parameters :
                 "{\"type\":\"object\",\"properties\":{}}");
        ds4_buf_putc(&b, '}');
        out = ds4_buf_take(&b);
    }

done:
    free(type);
    free(description);
    free(parameters);
    return out;
}

char *responses_namespace_function_schema_from_tool(const char *raw,
                                                           const char *namespace,
                                                           char **wire_name) {
    const char *p = raw;
    json_ws(&p);
    if (*p != '{') return NULL;
    p++;

    char *type = NULL;
    char *name = NULL;
    char *description = NULL;
    char *parameters = NULL;
    char *out = NULL;

    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto done;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto done;
        }
        p++;
        if (!strcmp(key, "type")) {
            free(type);
            if (!json_string(&p, &type)) {
                free(key);
                goto done;
            }
        } else if (!strcmp(key, "name")) {
            free(name);
            if (!json_string(&p, &name)) {
                free(key);
                goto done;
            }
        } else if (!strcmp(key, "description")) {
            free(description);
            if (!json_string(&p, &description)) {
                free(key);
                goto done;
            }
        } else if (!strcmp(key, "parameters") || !strcmp(key, "input_schema")) {
            free(parameters);
            if (!json_raw_value(&p, &parameters)) {
                free(key);
                goto done;
            }
        } else if (!json_skip_value(&p)) {
            free(key);
            goto done;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }

    if ((!type || !strcmp(type, "function")) && namespace && name && name[0]) {
        buf prompt_name = {0};
        ds4_buf_puts(&prompt_name, namespace);
        ds4_buf_puts(&prompt_name, name);

        buf b = {0};
        ds4_buf_puts(&b, "{\"name\":");
        json_escape(&b, prompt_name.ptr ? prompt_name.ptr : name);
        ds4_buf_puts(&b, ",\"description\":");
        json_escape(&b, description ? description : "");
        ds4_buf_puts(&b, ",\"parameters\":");
        ds4_buf_puts(&b, parameters ? parameters :
                 "{\"type\":\"object\",\"properties\":{}}");
        ds4_buf_putc(&b, '}');
        out = ds4_buf_take(&b);
        if (wire_name) *wire_name = xstrdup(name);
        ds4_buf_free(&prompt_name);
    }

done:
    free(type);
    free(name);
    free(description);
    free(parameters);
    return out;
}

static uint8_t parse_prop_schema_kind(const char **p) {
    json_ws(p);
    if (**p != '{') { (void)json_skip_value(p); return TOOL_PROP_UNKNOWN; }
    (*p)++;
    uint8_t kind = TOOL_PROP_UNKNOWN;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return TOOL_PROP_UNKNOWN;
        json_ws(p);
        if (**p != ':') { free(key); return TOOL_PROP_UNKNOWN; }
        (*p)++;
        json_ws(p);
        if (!strcmp(key, "type") && **p == '"') {
            char *t = NULL;
            if (!json_string(p, &t)) { free(key); return TOOL_PROP_UNKNOWN; }
            if (!strcmp(t, "string")) kind = TOOL_PROP_STRING;
            else if (!strcmp(t, "integer") || !strcmp(t, "number") || !strcmp(t, "boolean") ||
                     !strcmp(t, "array") || !strcmp(t, "object") || !strcmp(t, "null")) kind = TOOL_PROP_JSON;
            free(t);
        } else if (!json_skip_value(p)) {
            free(key);
            return TOOL_PROP_UNKNOWN;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p == '}') (*p)++;
    return kind;
}

static bool parse_schema_properties(const char *json, tool_schema_order *order) {
    const char *p = json;
    json_ws(&p);
    if (*p != '{') return false;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) return false;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            return false;
        }
        p++;
        if (!strcmp(key, "properties")) {
            free(key);
            json_ws(&p);
            if (*p != '{') return false;
            p++;
            json_ws(&p);
            while (*p && *p != '}') {
                char *prop = NULL;
                if (!json_string(&p, &prop)) return false;
                json_ws(&p);
                if (*p != ':') {
                    free(prop);
                    return false;
                }
                p++;
                const char *val_start = p;
                if (!json_skip_value(&p)) { free(prop); return false; }
                const char *kp = val_start;
                uint8_t kind = parse_prop_schema_kind(&kp);
                tool_schema_order_prop_push_kind(order, prop, kind);
                json_ws(&p);
                if (*p == ',') p++;
                json_ws(&p);
            }
            if (*p != '}') return false;
            p++;
        } else if (!strcmp(key, "required")) {
            free(key);
            json_ws(&p);
            if (*p != '[') return false;
            p++;
            json_ws(&p);
            while (*p && *p != ']') {
                char *rq = NULL;
                if (!json_string(&p, &rq)) return false;
                tool_schema_order_req_push(order, rq);
                json_ws(&p);
                if (*p == ',') p++;
                json_ws(&p);
            }
            if (*p != ']') return false;
            p++;
        } else {
            free(key);
            if (!json_skip_value(&p)) return false;
        }
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    return *p == '}';
}

void tool_schema_orders_add_json_wire(tool_schema_orders *orders,
                                             const char *json,
                                             const char *namespace,
                                             const char *wire_name,
                                             bool responses_tool_search) {
    if (!orders || !json) return;
    const char *p = json;
    json_ws(&p);
    if (*p != '{') return;
    p++;
    tool_schema_order order = {0};
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto done;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto done;
        }
        p++;
        if (!strcmp(key, "name")) {
            free(order.name);
            if (!json_string(&p, &order.name)) {
                free(key);
                goto done;
            }
        } else if (!strcmp(key, "input_schema") || !strcmp(key, "parameters")) {
            char *schema = NULL;
            if (!json_raw_value(&p, &schema)) {
                free(key);
                goto done;
            }
            parse_schema_properties(schema, &order);
            free(schema);
        } else if (!json_skip_value(&p)) {
            free(key);
            goto done;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (order.name) {
        if (namespace && namespace[0]) order.namespace = xstrdup(namespace);
        if (wire_name && wire_name[0]) order.wire_name = xstrdup(wire_name);
        order.responses_tool_search = responses_tool_search;
        tool_schema_orders_push(orders, order);
        memset(&order, 0, sizeof(order));
    }
done:
    tool_schema_order_free(&order);
}

tool_prop_kind tool_schema_orders_prop_kind(const tool_schema_orders *orders, const char *tool_name, const char *prop_name) {
    const tool_schema_order *o = tool_schema_orders_find(orders, tool_name);
    if (!o || !prop_name) return TOOL_PROP_UNKNOWN;
    for (int i = 0; i < o->len; i++)
        if (o->prop[i] && !strcmp(o->prop[i], prop_name)) return (tool_prop_kind)o->prop_kind[i];
    return TOOL_PROP_UNKNOWN;
}

/* Qwen4 渐进披露(use_tool)工具类型补全: 从历史 tool 消息里的 {"type":"function","function":{...}} 提取参数类型,
 * 只补充未在顶层 tools 声明的工具, 不覆盖已有项、不改渲染提示词与 KV 前缀。仅 ds4_chat_is_qwen4() 调用, DeepSeek 路零改动。 */
void tool_schema_orders_add_disclosed(tool_schema_orders *orders, const chat_msgs *msgs) {
    if (!orders || !msgs) return;
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (!m->role || strcmp(m->role, "tool") != 0 || !m->content) continue;
        for (const char *p = m->content; (p = strstr(p, "\"function\"")) != NULL; ) {
            const char *q = p;
            while (q > m->content && *q != '{' && *q != '\n') q--;
            if (*q != '{') { p += 10; continue; }
            const char *end = q; char *raw = NULL;
            if (!json_raw_value(&end, &raw)) { p += 10; continue; }
            char *fn = openai_function_schema_from_tool(raw);
            free(raw);
            if (fn) {
                tool_schema_orders parsed = {0};
                tool_schema_orders_add_json(&parsed, fn);
                if (parsed.len == 1 && parsed.v[0].name && !tool_schema_orders_find(orders, parsed.v[0].name)) {
                    tool_schema_orders_push(orders, parsed.v[0]);
                    memset(&parsed.v[0], 0, sizeof(parsed.v[0]));
                }
                tool_schema_orders_free(&parsed);
                free(fn);
            }
            p = end > p ? end : p + 10;
        }
    }
}
