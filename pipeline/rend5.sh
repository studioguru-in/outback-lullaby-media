# usage: rend5.sh scene...   renders 60 s loop at 15 fps 720p as S5_<scene>.mp4 using both cores
cd /home/claude/ol; mkdir -p seg5
for k in "$@"; do
  [ -f S5_$k.mp4 ] && continue
  OL_FPS=15 python3 fx3.py v567/$k.png cfg5/$k.json seg5/${k}_0.mp4 0 30 &
  OL_FPS=15 python3 fx3.py v567/$k.png cfg5/$k.json seg5/${k}_1.mp4 30 60
  wait
  printf "file ${k}_0.mp4\nfile ${k}_1.mp4\n" > seg5/$k.txt
  ffmpeg -loglevel error -y -f concat -safe 0 -i seg5/$k.txt -c copy S5_$k.mp4 && echo done $k
done
