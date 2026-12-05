# hour5.sh <v> <pass>
cd /home/claude/ol; v=$1
X="-c:v libx264 -preset faster -b:v 150k -maxrate 600k -bufsize 1200k -g 300 -pix_fmt yuv420p -x264-params aq-mode=3"
F="[0:v]trim=0:1203,setpts=PTS-STARTPTS[a];[1:v]trim=0:1203,setpts=PTS-STARTPTS[b];[2:v]trim=0:1203,setpts=PTS-STARTPTS[c];[a][b]xfade=transition=fade:duration=6:offset=1197[ab];[ab][c]xfade=transition=fade:duration=6:offset=2394,fade=in:st=0:d=4,fade=out:st=3297:d=300,format=yuv420p[v]"
IN="-stream_loop 20 -i S5_v${v}a.mp4 -stream_loop 20 -i S5_v${v}b.mp4 -stream_loop 20 -i S5_v${v}c.mp4"
if [ $2 = 1 ]; then ffmpeg -loglevel error -y $IN -filter_complex "$F" -map "[v]" -t 3597 $X -pass 1 -passlogfile p5_$v -an -f null /dev/null
else ffmpeg -loglevel error -y $IN -i a5_$v.m4a -filter_complex "$F" -map "[v]" -map 3:a -t 3597 $X -pass 2 -passlogfile p5_$v -c:a copy -movflags +faststart OL0$v.tmp.mp4 && mv OL0$v.tmp.mp4 OL0${v}_final.mp4; fi
