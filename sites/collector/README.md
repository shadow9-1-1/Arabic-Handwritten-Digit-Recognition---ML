# بخطّك

An Arabic, touch-first collector for ten handwritten digits per anonymous participant.
Build with `node scripts/build.mjs` and run `node scripts/validate-artifact.mjs`.
The Sites Worker uses D1 binding DB and the schema in drizzle/. Set independent
DRAW_INVITE and DRAW_EXPORT secrets on Sites. Share /# followed by the invitation
with volunteers. The separate export secret belongs only in the owner's local
sync configuration. No names, timestamps, device identifiers or IP addresses
are stored in the application database. One row contains all ten drawings.
The server accepts up to 50 submissions. An invitation can be forwarded, so the
course team must confirm writer participation and inspect label quality.
