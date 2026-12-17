/* asst_project.h — 项目注册表、隔离 scratch、实时 Git 状态与编程 Agent 工具(<=500 行守卫: 不挤爆 asst_internal.h)。 */
#ifndef DS4_ASST_PROJECT_H
#define DS4_ASST_PROJECT_H
#include "asst_internal.h"

#define ASST_PROJ_MAX 128

typedef struct {
    char id[ASST_ID_LEN + 1];
    char name[128];
    char path[ASST_PATH];
    char perm[16];          /* workspace | ask | readonly */
    long created;
    long updated;
} asst_project;

typedef struct {
    char xy[4];             /* "M.", ".M", "MM", "A.", "D.", "R.", "??", "UU" */
    char path[ASST_PATH];
} asst_git_file;

typedef struct {
    bool exists;
    bool is_git;
    bool detached;
    bool dirty;
    char branch[128];
    char head_sha[16];
    int ahead;
    int behind;
    int staged;
    int modified;
    int untracked;
    int changed;
} asst_git_state;

/* ---------------- 路径与会话扩展(asst_store.c / sbx_policy.c / sbx_guard.c) ---------------- */
bool asst_path_resolve_at(const char *base, const char *in, char *out, size_t n);
bool asst_session_new_ex(char id[ASST_ID_LEN + 1], const char *title, const char *first_msg, int sys_flags, const asst_project *proj);
void asst_guard_spec_for(const char *sid, const asst_gres *r, bool exec, asst_sbx_spec *sp);
char *asst_code_system_prompt(const char *first_msg, const asst_project *proj, int sys_flags);

/* ---------------- 项目管理(asst_project.c) ---------------- */
bool asst_project_get(const char *pid, asst_project *out);
bool asst_project_scratch(const char *pid, char *out, size_t n);
bool asst_session_project(const char *sid, asst_project *out);
void asst_session_roots(const char *sid, char *work, size_t wn, char *scratch, size_t sn, asst_project *proj_out);
void asst_projects_json(ds4_buf *b);
bool asst_project_op(const char *body, ds4_buf *out, char *err, size_t errn);
int asst_fs_browse(const char *in_path, ds4_buf *out);
char *asst_project_instructions(const asst_project *p);
char *asst_project_fact_line(const asst_project *p, bool zh);

/* ---------------- 实时 Git 引擎(asst_git.c) ---------------- */
void asst_git_probe(const char *dir, bool force, asst_git_state *st, asst_git_file *files, int max_files, int *nfiles);
void asst_git_state_json(const char *pid, const char *dir, bool force, bool with_branches, ds4_buf *out);
bool asst_git_diff_json(const char *dir, const char *rel_path, ds4_buf *out, char *err, size_t errn);
bool asst_git_checkout(const char *dir, const char *branch, bool create, char *err, size_t errn);
void asst_git_emit_event(const char *sid, const asst_project *p);

/* ---------------- 编程 Agent 工具(tools/tool_code.c & sbx_toolbox.c) ---------------- */
typedef struct { const char *root; const char *glob; } asst_find_args;
typedef struct { const char *root; const char *pattern; const char *glob; bool regex; bool icase; int context; int max_hits; } asst_csearch_args;
typedef struct { const char *path; const char *trash; } asst_del_args;

char *asst_fs_find(void *a);
char *asst_fs_delete(void *a);
char *asst_fs_edit_code(void *a);
char *asst_fs_search_code(void *a);
bool asst_code_tool_offered(const char *name);
const char *asst_toolbox_code_desc(void);

/* ---------------- 文件与校验扩展(asst_file.c / asst_verify.c) ---------------- */
char *asst_file_mentioned_missing_at(const char *root, const char *answer);

#endif
