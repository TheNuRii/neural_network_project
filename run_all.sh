#!/bin/bash

SCRIPT="zbieranie_danych_paczki_poprawione.m"

for BATCH in 7 8; do
    echo "========================================"
    echo "  START: Paczka $BATCH  |  $(date '+%H:%M:%S')"
    echo "========================================"

    octave --no-gui --eval "
      addpath('/usr/local/share/openEMS/matlab');
      addpath('/usr/local/share/CSXCAD/matlab');
      batch_number = $BATCH;
      run('$PWD/$SCRIPT')
    "

    echo "GOTOWA: Paczka $BATCH | $(date '+%H:%M:%S')" >> postep.log
done

echo "Wszystkie paczki skonczone! $(date)"
paplay /usr/share/sounds/freedesktop/stereo/complete.oga 2>/dev/null || true
