#!/bin/bash

octave --no-gui --eval "
  addpath('/usr/local/share/openEMS/matlab');
  addpath('/usr/local/share/CSXCAD/matlab');
  batch_number = 12;
  disp(['Numer paczki: ', num2str(batch_number)]);
  disp(['Nazwa pliku: zebrane_dane_paczka_', num2str(batch_number), '.csv']);
"
