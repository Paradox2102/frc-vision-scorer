// SQLite ABI shims. The C boundary only adapts output pointers, NUL-terminated
// filenames, transient buffer ownership and SQLite's 32-bit length arguments.
#include <sqlite3.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

sqlite3 *pxdb_open(const uint8_t *path, size_t len, int32_t readonly) {
    if (!sqlite3_threadsafe() || !len || len > INT_MAX || memchr(path, 0, len)) return NULL;
    char *name = sqlite3_malloc64(len + 1);
    if (!name) return NULL;
    memcpy(name, path, len);
    name[len] = 0;
    sqlite3 *db = NULL;
    int flags = readonly ? SQLITE_OPEN_READONLY : SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
    int rc = sqlite3_open_v2(name, &db, flags | SQLITE_OPEN_FULLMUTEX, NULL);
    sqlite3_free(name);
    if (rc != SQLITE_OK || sqlite3_busy_timeout(db, 30000) != SQLITE_OK) {
        sqlite3_close(db);
        return NULL;
    }
    return db;
}

sqlite3_stmt *pxdb_prepare(sqlite3 *db, const uint8_t *sql, size_t len) {
    if (!len || len > INT_MAX || memchr(sql, 0, len)) return NULL;
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(db, (const char *)sql, (int)len, &stmt, NULL);
    return rc == SQLITE_OK ? stmt : NULL;
}

int32_t pxdb_script(sqlite3 *db, const uint8_t *sql, size_t len) {
    if (len > INT_MAX || (len && memchr(sql, 0, len))) return SQLITE_ERROR;
    char *script = sqlite3_malloc64(len + 1);
    if (!script) return SQLITE_NOMEM;
    if (len) memcpy(script, sql, len);
    script[len] = 0;
    int rc = sqlite3_exec(db, script, NULL, NULL, NULL);
    sqlite3_free(script);
    return rc;
}

int32_t pxdb_bind(sqlite3_stmt *s, int32_t pos, int32_t blob, const uint8_t *src, size_t len) {
    if (len > INT_MAX) return SQLITE_TOOBIG;
    if (!len) src = (const uint8_t *)"";
    if (blob) return sqlite3_bind_blob(s, pos, src, (int)len, SQLITE_TRANSIENT);
    return sqlite3_bind_text(s, pos, (const char *)src, (int)len, SQLITE_TRANSIENT);
}

// A NULL result from sqlite3_column_blob also represents a zero-byte blob.
// Return that as empty bytes. The caller handles SQL NULL by column type.
int32_t pxdb_copy(sqlite3_stmt *s, int32_t col, uint8_t *dest, size_t len) {
    const void *src = sqlite3_column_blob(s, col);
    if (len != (size_t)sqlite3_column_bytes(s, col)) return SQLITE_MISMATCH;
    if (len && !src) return SQLITE_NOMEM;
    if (len) memcpy(dest, src, len);
    return SQLITE_OK;
}

int32_t pxdb_column_name(sqlite3_stmt *s, int32_t col, uint8_t *dest, size_t len) {
    const char *src = sqlite3_column_name(s, col);
    if (!src) return -1;
    size_t n = strlen(src);
    if (n > INT_MAX) return -1;
    if (n <= len) memcpy(dest, src, n);
    return (int32_t)n;
}

// Both handles refer to the main schema. SQLite takes C strings here.
sqlite3_backup *pxdb_backup(sqlite3 *dest, sqlite3 *source) {
    return sqlite3_backup_init(dest, "main", source, "main");
}
