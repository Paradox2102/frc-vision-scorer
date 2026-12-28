// Optional Linux desktop surface. Load GTK only for an interactive session.
// All entry points and GTK callbacks run on the HTTP reactor's main thread.
#include <stddef.h>
#include <stdint.h>

#ifdef __linux__
#include <dlfcn.h>
#include <string.h>

#define GTK_API(X) \
    X(int, gtk_init_check, (int *, char ***)) \
    X(void *, gtk_window_new, (int)) \
    X(void, gtk_window_set_title, (void *, const char *)) \
    X(void, gtk_window_set_default_size, (void *, int, int)) \
    X(void, gtk_container_add, (void *, void *)) \
    X(void, gtk_widget_destroy, (void *)) \
    X(void, gtk_widget_show_all, (void *)) \
    X(void *, gtk_message_dialog_new, (void *,int,int,int,const char *, ...)) \
    X(void, gtk_message_dialog_format_secondary_text, (void *,const char *, ...)) \
    X(int, gtk_show_uri_on_window, (void *, const char *, uint32_t, void *)) \
    X(int, gtk_events_pending, (void)) \
    X(int, gtk_main_iteration_do, (int)) \
    X(unsigned long, g_signal_connect_data, (void *,const char *,void (*)(void),void *,void *,int)) \
    X(void, g_object_unref, (void *)) \
    X(void *, webkit_web_context_new_ephemeral, (void)) \
    X(void *, webkit_web_view_new_with_context, (void *)) \
    X(void, webkit_web_view_load_uri, (void *,const char *)) \
    X(void *, webkit_navigation_policy_decision_get_navigation_action, (void *)) \
    X(void *, webkit_navigation_action_get_request, (void *)) \
    X(const char *, webkit_uri_request_get_uri, (void *)) \
    X(void, webkit_policy_decision_ignore, (void *))

#define DECLARE(ret,name,args) static ret (*name) args;
GTK_API(DECLARE)

#define CONNECT(obj,event,cb) g_signal_connect_data(obj,event,(void (*)(void))cb,NULL,NULL,0)
static void *window;
static char prefix[128];

static int navigate(void *view, void *decision, int kind, void *data) {
    (void)view;
    (void)data;
    if (kind != 0 && kind != 1) return 0; // NavigationAction, NewWindowAction
    void *action = webkit_navigation_policy_decision_get_navigation_action(decision);
    void *req = action ? webkit_navigation_action_get_request(action) : NULL;
    const char *uri = req ? webkit_uri_request_get_uri(req) : NULL;
    if (uri && strncmp(uri, prefix, strlen(prefix)) == 0) return 0;
    if (uri && (strncmp(uri, "https://", 8) == 0 || strncmp(uri, "http://127.0.0.1:", 17) == 0))
        gtk_show_uri_on_window(window, uri, 0, NULL);
    webkit_policy_decision_ignore(decision);
    return 1;
}

static void answered(void *dialog, int result, void *data) {
    (void)data;
    gtk_widget_destroy(dialog);
    if (window && result == -5) gtk_widget_destroy(window); // GTK_RESPONSE_OK
}

static int confirm_close(void *self, void *event, void *data) {
    (void)event;
    (void)data;
    // Modal to GTK, asynchronous to Blood so requests and shutdown keep progressing.
    void *dialog = gtk_message_dialog_new(self, 3, 2, 5, "%s",
        "Close the launcher and stop its Parallax server?");
    gtk_message_dialog_format_secondary_text(dialog, "%s",
        "Any active match on this server will be interrupted.");
    CONNECT(dialog, "response", answered);
    gtk_widget_show_all(dialog);
    return 1;
}

static void destroyed(void *widget, void *data) {
    (void)widget;
    (void)data;
    window = NULL;
}

int pxui_open(const uint8_t *input, size_t len) {
    char url[sizeof prefix];
    if (window || !len || len >= sizeof url) return 0;
    memcpy(url, input, len);
    url[len] = 0;
    const char *hash = strchr(url, '#');
    if (!hash) return 0;
    memcpy(prefix, url, hash - url);
    prefix[hash - url] = 0;
    // libwebkit2gtk-4.1 links GTK 3 and GObject. dlsym searches dependencies.
    void *lib = dlopen("libwebkit2gtk-4.1.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 0;
    // GTK registers process-global types, so the module stays loaded until exit.
#define LOAD(ret,name,args) if (!(name = (ret (*) args)dlsym(lib,#name))) return 0;
    GTK_API(LOAD)
    if (!gtk_init_check(NULL, NULL)) return 0;
    void *context = webkit_web_context_new_ephemeral();
    if (!context) return 0;
    void *view = webkit_web_view_new_with_context(context);
    g_object_unref(context);
    if (!view) return 0;
    window = gtk_window_new(0);
    gtk_window_set_title(window, "Parallax Launcher");
    gtk_window_set_default_size(window, 990, 790);
    CONNECT(view, "decide-policy", navigate);
    CONNECT(window, "delete-event", confirm_close);
    CONNECT(window, "destroy", destroyed);
    gtk_container_add(window, view);
    gtk_widget_show_all(window);
    webkit_web_view_load_uri(view, url);
    return 1;
}

int pxui_poll(void) {
    for (int i = 0; i < 64 && window && gtk_events_pending(); i++)
        gtk_main_iteration_do(0);
    return window != NULL;
}

void pxui_close(void) {
    if (window) gtk_widget_destroy(window);
}
#else
int pxui_open(const uint8_t *input, size_t len) { (void)input; (void)len; return 0; }
int pxui_poll(void) { return 0; }
void pxui_close(void) {}
#endif
