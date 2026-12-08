# Lessons: which pools RogueTrader counts as relevant

## Filters (check these first)
1. **Drop pools from an earlier session, even ones that held hard.** He rejected the 6.1 offer (rejection 6.3) and the 4.3 bid (rejection 12.7) on this rule. Two exceptions:
   - a very large unbroken swing that is the nearest anchor, like the 33.7 minor;
   - rarely, a pool that price worked first, like the 3.2 offer (3 closes inside, rejection 2.8).
2. **Keep one pool per same-side stack: the newest and closest one, preferring a swing minor over protections at the same level.** This rule beats every rejection rule below.
   - Kept the 5.0 minor bid over the 4.9 minor and the 3.5 bid (rejections 11.6–12.3).
   - Kept the 8.4 minor over the 7.3 and 7.8 minors.
   - Kept the 4.4 minor front-run over the 4.5 and 4.8 offers.
   - Kept the 3.5 and 3.6 minors over the 2.6 offer, even though that offer held with a rejection of 6.2.
   - Exception: an anchor major or a target major may overlap the kept pool, like the 15.1 major over P10.
3. **Drop small protections under about 3 ATR unless one of these holds:**
   - a rejection of 5.5 or more, and no swing minor in the same stack (the 2.8 offers, 6.6 and 5.7);
   - it held with many closes just outside and a rejection of 4 or more (the 2.6 offer: 14 outside, rejection 4.0);
   - it started the leg (the 2.6 bid);
   - it was front-run with a run of 14 or more (the 2.9 bid, 14.4).
4. **A major counts only as an anchor or a target.** These failed: the 6.8, 13.8 and 16.8 majors (sliced through) and the 19.1 major (held, but rejection 1.1).

## Respected (price reached the pool)
5. **A rejection of 5.5 or more counts, whether the pool held or broke later**, as long as it survives filters 1–3. Examples: the 3.7, 4.0, 4.3 and 2.8 offers, the 3.7 bid, and the 5.9, 5.0 and 3.5 minors (the 3.5 minor's rejection was 5.8).
6. **A held pool counts with a smaller rejection in two cases:**
   - no closes inside and a rejection of 5 or more (the 4.4 bid, 5.3);
   - 1 or more closes inside (or many just outside) and a rejection of 4 or more (the 4.6 offer 4.4, the 5.0 bid 5.1).

   These failed: the 4.0 offer (no closes inside, rejection 4.7) and held pools with rejections under 2.5, such as the 4.5 bid (1.3) and the 3.4, 4.0 and 4.9 offers.
7. **A held swing kept by the stack rule, with 9 or more closes inside, counts even with a rejection of about 1.4.** Examples: the 6.9 and 8.4 minors. The 7.8 minor failed (7 closes inside, rejection 1.6).
8. **A broken pool with a rejection under 5.5 counts only in three cases:**
   - price worked it first: 3 or more visits, 6 or more closes inside, and a rejection of 2.5 or more (the 5.6 bid, the 5.6 minor with 13 inside and rejection 3.1, the 6.1 minor, the 4.2 offer);
   - it was the protection that started the leg (the 3.9 offer, the 2.6 bid);
   - it was a swing minor that price sat just outside for 10 or more closes (the 6.3 minor).

   Every 2-visit minor fails (7.3, 10.9), and so does the 9.9 minor (rejection 1.5).

## Front-run (price never touched the pool)
9. **An untouched pool counts when all of these hold:**
   - price came within about 2.5 ATR, then ran 5.7 or more away;
   - the pool is 3.5 ATR or larger (2.9 or larger if the run was 14 or more);
   - it is the closest pool in its stack.

   Relevant: the 5.1, 4.7 and 4.2 pools (runs of 12 or more); the 6.1, 4.4 and 3.5 bids; the 4.4 minor; the 2.9 bid.
10. **Front-run fails in these cases:**
    - the run was under 5.7: the 3.1–3.4 offers (runs 4.0–4.4), the 2.9 offer (4.9), and the 4.4 and 5.5 bids;
    - the approach was over 2.5: the 4.8 bid (2.9);
    - the pool is small and the run modest: the 2.8 offer with 9.4 ("no real relevance");
    - it sat behind a closer pool: the 7.8 offer, the 7.2–7.6 minors, the 5.5–5.8 offers, and the 6.7 and 8.7 minors.
11. **Late-session exception:** an unbroken protection of 4.5 or more that marks the session's final low or high counts even with a short run. Example: the 4.7 bid (run 1.9), "sets up aggressive move going into next session". Smaller ones fail.

## Anchor
12. **An anchor is the nearest unbroken swing (minor or major) on each side at session end.** Approach and run don't matter. Relevant: the 8.5, 11.6 and 18.1 minors, the 15.1, 26.2 and 33.7 majors, and the earlier-session 33.7 minor.
13. **An anchor fails when a closer unbroken swing sits in front of it, or when the pool is only a protection.** Failed: the 21.5, 15.3, 12.6, 11.2 and 10.4 minors, the 14.0 major, and the earlier-session 24.6 and 18.7 minors (both behind the 26.2 major).

## Target
14. **A target is the opposite-side swing pool from the same swing that brought price into, or close to, a picked pool, including front-run pools.** Prefer the further, larger swing: the 8.3 minor, and the 6.2 major ("could be used for target off P18", even though price sliced through it later). A target that price reached and that held can be taken, like the 3.6 minor (9 closes just outside, rejection 3.3).
15. **A small protection close to the entry pool is not a target.** Example: the 4.1 offer ("P16 is too close to the entry pool").

## Order of checks
16. Earlier session → stack → small size → untouched pools (front-run, then the late-session case, then anchor) → rejection of 5.5 or more → held pools → broken pools → target.

## Taking
- **Shared traits:** from the current session, the kept pool in its stack, and early in the move or at the leg's start.
- **Plus at least one of these:**
  - a rejection of 5.3 or more (the 3.7, 4.0, 4.3 and 2.8 offers; the 4.4 bid; the 5.9, 5.0 and 3.5 minors);
  - held, with closes inside or just outside, and a rejection of 4 or more (the 4.6 and 2.6 offers, the 5.0 bid);
  - worked first (repeated visits or closes inside), then a rejection of 2.7 or more (the 4.2 offer, the 5.6 bid, the 5.6 and 6.1 minors, the 3.2 earlier-session offer);
  - the protection that started the leg (the 3.9 offer, the 2.6 bid);
  - a front-run with a run of 12 or more (the 5.1, 4.7 and 4.2 pools);
  - a reached target swing that held with a rejection of 3 or more (the 3.6 minor);
  - a very large unbroken earlier-session anchor (the 33.7 minor).
- **Relevant but not taken:** pools that were only worked (the 8.4 and 6.9 minors), the broken 2.8 offer, the 6.3 minor, front-runs with runs under 12, current-session anchors and majors, and untouched targets.
