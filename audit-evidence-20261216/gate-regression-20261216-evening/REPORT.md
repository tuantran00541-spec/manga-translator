# Gate regression — evening of 2026-12-16 (main 241b3460b)

Release gate: 35 failed (a962f9ed6, run 49760042690) -> 62 failed (241b3460b, run 49794835229).
Local paired run: 72 failed at 241b3460b; 42 of those already failed at a962f9ed6; 30 new.

New-failure causes (verified by running the failing tests):
- I-R3 blocker recording broken again by job_rendering rewrite in 4ca9c2be0:
  test_render_stage_records_blocker_* fail with KeyError 'render_blockers'
  (in-memory page never receives render_blockers; report counter still increments).
- Render/lettering/size-band tests drifted after Zero-Font unification
  (dea218718, 4ca9c2be0, 3b234f2d6): behaviour changed deliberately,
  expectations not updated. Includes tests referencing removed
  app/static/fonts/default.ttf (FileNotFoundError).
- Rescue tests drifted after post-clean rescue (1d897a52f):
  test_api_inpaint ai_rescue, test_d4_d5_fixes prerender rescue.

Files: failures-241b3460b.txt (72 local), failures-already-at-a962f9ed6.txt (42).
Delta = 30 new failures (comm -23 between the two files).
