#!/bin/sh
# one part: rest.sh <resting|moved> <first-last start> <whole|band>
exec ./ladder "$2" "$3" out/none "$1" > "out/$1-$3-$2.txt"
