# بخطّك • Handwriting review

This is an owner-private companion Site. Keep the Sites audience restricted to the
owner. Both the page and its read-only API rely on that access policy. Never
publish this project to the public collection site. The dashboard Worker signs a
read-only ticket valid for 30 seconds with the REVIEW_SIGNING_KEY secret shared
by the two Sites. The collector checks both the ticket and the dashboard origin.
The dashboard does not write to the database or store strokes in browser storage.

Run `node scripts/build.mjs` and `node scripts/validate-artifact.mjs` to build
and check the Worker. It reads newly submitted sets every five
seconds when the dashboard is visible. Reload to rebuild the full list.
The IDs correspond to files in external_test. Each submission represents one
anonymous set, not proof of a distinct participant.
