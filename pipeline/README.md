# Outback Lullaby pipeline

- `animate2.py`: upgraded living-painting rig (v2, approved by Sir on 30 Nov 2026). Every motion is periodic over 60 s, so loops are seamless.
- `fire2.py`: builds the 10-minute fire layer (`fire_layer.npy`). Scene mixes (camp, sky, billabong) are made from it, as in the session notes.
- `camp.png`, `sky.png`, `bill.png`: video #2 paintings (1464x823 captures).
- `camp2.json`: v2 config for the Camp scene. Sky and Billabong v2 configs are still to be tuned.
- Encoding for GitHub (<100 MB): 1280x720, 15 fps, x264 2-pass 150 kbps video, AAC 48 kbps (1 hour) or 40 kbps (3 hours).
