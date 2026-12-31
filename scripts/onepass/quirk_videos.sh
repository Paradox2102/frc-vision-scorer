#!/usr/bin/env bash
# Edited copies of a hand-labelled broadcast that reproduce odd event setups. A good pipeline scores them all the same.
#   bash scripts/onepass/quirk_videos.sh SOURCE.mp4 OUTDIR     (San Diego panel layout: main 0-703, corners from row 743)
set -euo pipefail
src=$1 out=$2; mkdir -p "$out"
main="crop=1920:703:0:0,hflip" left="crop=932:336:0:744" right="crop=932:336:980:744" score="crop=1024:130:448:0"
declare -A edit=(
  [mirrored_main]="[0]split=3[a][b][c];[b]$main[m];[c]crop=1920:130:0:0[h];[a][m]overlay=0:0[x];[x][h]overlay=0:0[v]"
  [swapped_corners]="[0]split=3[a][b][c];[b]$left[l];[c]$right[r];[a][r]overlay=0:744[x];[x][l]overlay=980:744[v]"
  [moved_scoreboard]="[0]split=2[a][b];[b]$score[h];[a]drawbox=448:0:1024:130:black:fill[x];[x][h]overlay=448:950[v]"
  [added_slide]="[0]drawbox=700:745:520:255:0x1b3a8a:fill,drawbox=980:775:200:200:white:fill,drawbox=1010:805:60:60:black:fill,drawbox=1090:805:60:60:black:fill,drawbox=1010:885:60:60:black:fill[v]"
  [everything]="[0]split=5[a][b][c][d][e];[b]$main[m];[c]$left[l];[d]$right[r];[e]$score[h];[a][m]overlay=0:0[p];[p][r]overlay=0:744[q];[q][l]overlay=980:744[s];[s]drawbox=0:0:1920:130:black:fill,drawbox=700:745:520:200:0x1b3a8a:fill[t];[t][h]overlay=448:950[v]"
)
for name in "${!edit[@]}"; do
  [ -s "$out/$name.mp4" ] || ffmpeg -v error -y -i "$src" -filter_complex "${edit[$name]}" -map "[v]" -an -fps_mode passthrough \
    -c:v h264_nvenc -preset p5 -cq 20 -b:v 0 "$out/$name.part.mp4" && mv "$out/$name.part.mp4" "$out/$name.mp4" 2>/dev/null || true
done
