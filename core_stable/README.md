# core_stable

A frozen copy of the decoder modules as last promoted to production. The
receiver can run these in production while the modules in `../core` run in
shadow on the same samples (`start_receiver.py --core core_stable --shadow-core
core --shadow-log DIR`), so a change to the decoder can be compared against the
proven one on live traffic before it is promoted. See `docs/receiver.md`.

Do not edit these files. Replace them wholesale from `../core` when a new
version is promoted. Last promoted: 2026-12-25 (FLEX checksum repair, POCSAG copy voting).
