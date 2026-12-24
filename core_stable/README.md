# core_stable

A frozen copy of the decoder modules exactly as they ran on p340 through
December 2026. The receiver can run these as the production decoder while the
modules in `../core` run in shadow on the same samples (`start_receiver.py
--core core_stable --shadow-core core`), so a change to the decoder can be
compared against the proven one on live traffic before it is promoted.

Do not edit these files. Replace them wholesale when a new version is promoted.
