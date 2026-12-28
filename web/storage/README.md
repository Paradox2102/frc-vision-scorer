# SQLite storage for the Blood scorer

The `storage` package opens existing Parallax SQLite files directly. It uses
the schema, named statements and migration plans from `domain`. The small
`sqlite.c` adapter translates buffer sizes and lifetimes at the SQLite ABI.
Build hosts need the SQLite headers and linker library, e.g. Ubuntu's
`libsqlite3-dev`. Runtime hosts need libsqlite3 3.37 or newer.

## Connection lifetime

Add `Dep {name:"storage",allow_ffi:true}` to a consuming Blood package.
Open one handle per request or worker and initialize the database once when
the server starts. A linear `Database` must be closed exactly once.

```blood
pub fn main() -> u8 fails { storage.Error } {
    provide { std.sys.Host, storage.SQLite } {
        let db = storage.open("frc_scorer.db")?
        defer storage.close(move db)
        storage.init_db(db)?
        let _ = storage.get_history(db,false)?
    }
    0
}
```

The host chooses the path. Use `open_readonly` for consumers that must never
create a database. An absent row returns `.None` from single-result lookups.
Database failures include the stage and numeric SQLite error code. The
SQLite library must support threading. Each connection requests SQLite serialized mode and waits up to 30 seconds for another writer. Operations that change
several tables open and close their own transactions.

## Working with records

- `events.blood` accepts typed `Event`, `Match`, `RobotScores` and
  `ScoringEvent` values. `save_schedule` imports an entire event, including
  one-based roster positions. `save_match_results` applies a JSON patch in a
  single transaction. `get_history(db,true)` includes unscored and empty events.
- `replays.blood` stores replay paths, render status, timing data, linked
  rosters and HUD label edits. The same functions serve HTTP and worker
  callers. `set_render_status` checks the allowed artifact fields before
  executing an update.
- `identities.blood` handles identities, crops, timeline segments and
  bindings. `correct_replay_identity` in `corrections.blood` updates the
  identity and roster and uses the crop's original model tag for verified
  gallery rows. A missing HUD correction log is reported in the result.
- `gallery.blood` takes an explicit model identifier on reads. Supply
  `active_model()` for the default. Historical untagged embeddings stay
  associated with DINOv2. `BinaryRow` holds the JSON fields plus optional
  raw embedding and image bytes. HTTP presentation helpers omit embeddings.
- `anchors.blood` takes `AnchorStore {root,scope,event_key}`, where
  `root` normally points to `data/event_anchors` and `scope` is the live
  or evaluation namespace. `replace_event_anchors` writes new JPEG tiles
  before committing, then retires old files. It rolls back on a write
  failure. `fetch`, `replace` and `clear` accept a database path directly.

## Verification

Run from `web/`.

```sh
blood test storage --engine native
blood check storage
blood lint storage
```

The tests use SQLite in memory and an isolated filesystem for anchor tiles
and replay metadata. They cover historical schemas, repeated migrations,
rollback, binary fidelity, empty results and read/write behavior. For a
cross-runtime check, use a disposable database and tile root. Seed an event,
match, replay, crop, identity and anchor with the original writers. Reopen
with Blood, change scores and identity, replace the lineup, then read the
rows and JPEG bytes back through the original readers. Check both
`PRAGMA integrity_check` and `PRAGMA foreign_key_check` on the same file.
