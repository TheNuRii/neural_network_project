close all
clearvars -except batch_number
clc
addpath('/usr/local/share/openEMS/matlab');

%=============================================%
% 0. Konfiguracja                             |
%=============================================%
%grupa
k = 2;

%rdzenie(uzywane tylko przez Octave i Matlab, jesli chcesz edytowac OpenEMS to zjedz nizej do symulacji w petli)
cores = 6;

% ---ZARZĄDZANIE PACZKAMI--- %
batch_size = 200; % Ile symulacji w jednej paczce(nie ruszaj!)
batch_number = batch_number; % <--- TUTAJ ZMIENIASZ NUMER PACZKI (od 1 do 16)

%==========================================================================================%
%OSTRZERZENIE!!! Edycja ponizszego kodu może zakończyc się uszkodzeniem komputera,         |
%spaleniem procesora, implozją słonca, dwójką z Metod Numerycznych.                        |
%==========================================================================================%

% Definicja zakresów
distances_to_test   = linspace(200, 2000, 20);
separations_to_test = linspace(200, 400, 4);
shifts_to_test      = linspace(0, 10000, 40);

% Generowanie wszystkich możliwych kombinacji
[D, S, SH] = ndgrid(distances_to_test, separations_to_test, shifts_to_test);
all_combinations = [D(:), S(:), SH(:)]; % Tworzy macierz 3200 wierszy na 3 kolumny
total_simulations = size(all_combinations, 1);

% Obliczanie, od którego do którego indeksu ma liczyć ta paczka
start_idx = (batch_number - 1) * batch_size + 1;
end_idx = min(batch_number * batch_size, total_simulations);

% Dynamiczna nazwa pliku - każda paczka ma swój własny plik!
filename = ['zebrane_dane_paczka_', num2str(batch_number), '.csv'];

% Otwarcie pliku i zapis nagłówka
fid = fopen(filename, 'w');
fprintf(fid, 'diff_line_distance,separation,diff_line_shift_from_edge,s431_dB_av,diff_processing_gain\n');

confirm_recursive_rmdir(false);
setenv('OMP_NUM_THREADS', num2str(cores));

%================================================================%

disp(['Rozpoczynam paczkę nr: ', num2str(batch_number)]);
disp(['Symulacje od ', num2str(start_idx), ' do ', num2str(end_idx), ' z ', num2str(total_simulations)]);


for idx = start_idx:end_idx

    % Pobranie konkretnych wartości z wielkiej listy dla obecnego kroku
    d = all_combinations(idx, 1);
    s = all_combinations(idx, 2);
    sh = all_combinations(idx, 3);

    disp('---------------------------------------------------------');
    disp(['Paczka ', num2str(batch_number), ' | Postęp: [', num2str(idx - start_idx + 1), '/', num2str(end_idx - start_idx + 1), ']']);
    disp(['Parametry: distance=', num2str(d), ', separation=', num2str(s), ', shift=', num2str(sh)]);
    disp('---------------------------------------------------------');

    diff_line_distance = d;
    separation = s;
    diff_line_shift_from_edge = sh;
    diff_line_length = 16000 + (k - 1) * 250;
    %=========================================================================%
    %---------------------------SYMULACJA W OPENEMS---------------------------%
    %=========================================================================%
    % Setup the Simulation
    physical_constants;
    unit = 1e-6; % specify everything in um

    substrate_length     = 30000;
    substrate_width = 12000;
    air_spacer      = 4000;  % air spacer above the substrate

    msl_width               = 500;
    msl_substrate_thickness = 254;

    strip_width               = 500;
    strip_substrate_thickness = 512;

    connect_via_rad =  500/2;
    connect_via_gap = 1250/2;

    substrate_epr    = 3.66;
    substrate_kappa  = 1e-3 * 2*pi*2.45e9 * EPS0*substrate_epr; % substrate losses

    f_max = 5e9;

    resolution = 3*10^8/f_max/substrate_epr/40*10^6;
    edge_res   = resolution/10;
    feed_shift = 10*resolution;

    meas_shift = diff_line_length*2/3;

    %% Setup FDTD Parameters & Excitation Function
    FDTD = InitFDTD('EndCriteria',10^-4,'NrTS', 0.2*10^5);
    FDTD = SetGaussExcite( FDTD, f_max/2, f_max/2);
    BC   = {'PML_8' 'PML_8' 'PML_8' 'PML_8' 'PEC' 'PML_8'};
    FDTD = SetBoundaryCond( FDTD, BC );

    %% Setup CSXCAD Geometry & Mesh
    CSX = InitCSX();
    edge_mesh  = [-1/3 2/3]*edge_res; % 1/3 - 2/3 rule for 2D metal edges

    mesh.x = SmoothMeshLines( [-connect_via_gap 0 connect_via_gap], 2*edge_res, 1.5 );
    mesh.x = SmoothMeshLines( [-substrate_length/2 mesh.x substrate_length/2], resolution, 1.5);
    mesh.y = SmoothMeshLines( [0 msl_width/2+edge_mesh substrate_width/2], resolution/4 , 1.5);
    mesh.y = sort(unique([-mesh.y mesh.y]));
    mesh.z = SmoothMeshLines( [linspace(-strip_substrate_thickness,0,5) linspace(0,strip_substrate_thickness,5) linspace(strip_substrate_thickness,msl_substrate_thickness+strip_substrate_thickness,5) 2*strip_substrate_thickness+air_spacer] , resolution );
    CSX = DefineRectGrid( CSX, unit, mesh );

    % Create Substrate
    CSX = AddMaterial( CSX, 'RO4350B' );
    CSX = SetMaterialProperty( CSX, 'RO4350B', 'Epsilon', substrate_epr, 'Kappa', substrate_kappa );
    start = [mesh.x(1),   mesh.y(1),   -strip_substrate_thickness];
    stop  = [mesh.x(end), mesh.y(end), +strip_substrate_thickness+msl_substrate_thickness];
    CSX = AddBox( CSX, 'RO4350B', 0, start, stop );

    % Create a PEC called 'metal' and 'gnd'
    CSX = AddMetal( CSX, 'gnd' );
    CSX = AddMetal( CSX, 'signal' );

    % Create input EMI strip line port (incl. metal strip line)
    start = [-substrate_length/2 -strip_width/2  0];
    stop  = [0            +strip_width/2  0];
    [CSX,port{1}] = AddStripLinePort( CSX, 100, 1, 'signal', start, stop, strip_substrate_thickness, 'x', [0 0 -1], 'ExcitePort', true, 'FeedShift', feed_shift, 'MeasPlaneShift', meas_shift );

    % Create MSL port on top (receiver)
    start = [substrate_length/2  -strip_width/2 strip_substrate_thickness+msl_substrate_thickness];
    stop  = [0            +strip_width/2 strip_substrate_thickness];
    [CSX,port{2}] = AddMSLPort( CSX, 100, 2, 'signal', start, stop, 'x', [0 0 -1], 'MeasPlaneShift', meas_shift );

    % Create 1st port from differential pair on top
    start = [substrate_length/2-diff_line_shift_from_edge  -3*msl_width/2-diff_line_distance strip_substrate_thickness+msl_substrate_thickness];
    stop  = [substrate_length/2-diff_line_shift_from_edge-diff_line_length            -msl_width/2-diff_line_distance strip_substrate_thickness];
    [CSX,port{3}] = AddMSLPort( CSX, 100, 3, 'signal', start, stop, 'x', [0 0 -1], 'MeasPlaneShift', meas_shift );
    % Create 2nd port from differential pair on top
    start = [substrate_length/2-diff_line_shift_from_edge  -5*msl_width/2-diff_line_distance-separation strip_substrate_thickness+msl_substrate_thickness];
    stop  = [substrate_length/2-diff_line_shift_from_edge-diff_line_length            -3*msl_width/2-diff_line_distance-separation strip_substrate_thickness];
    [CSX,port{4}] = AddMSLPort( CSX, 100, 4, 'signal', start, stop, 'x', [0 0 -1], 'MeasPlaneShift', meas_shift );

    % transitional via
    start = [0, 0, 0];
    stop  = [0, 0, strip_substrate_thickness+msl_substrate_thickness];
    CSX = AddCylinder(CSX, 'signal', 100, start, stop, connect_via_rad);

    % metal plane between strip line and MSL, including hole for transition
    p(1,1) = mesh.x(1);
    p(2,1) = mesh.y(1);
    p(1,2) = 0;
    p(2,2) = mesh.y(1);
    a=linspace(-pi, pi, 61);
    for i=1:length(a)
      p(1,end+1) = connect_via_gap*sin(a(i));
      p(2,end)   = connect_via_gap*cos(a(i));
    end
    p(1,end+1) = 0;
    p(2,end  ) = mesh.y(1);
    p(1,end+1) = mesh.x(end);
    p(2,end  ) = mesh.y(1);
    p(1,end+1) = mesh.x(end);
    p(2,end  ) = mesh.y(end);
    p(1,end+1) = mesh.x(1);
    p(2,end  ) = mesh.y(end);
    CSX = AddPolygon( CSX, 'gnd', 1, 'z', strip_substrate_thickness, p);

    %% Write/Show/Run the openEMS compatible xml-file
    Sim_Path = 'tmp';
    Sim_CSX = 'strip2msl.xml';

    [status, message, messageid] = rmdir( Sim_Path, 's' ); % clear previous directory
    [status, message, messageid] = mkdir( Sim_Path ); % create empty simulation folder

    WriteOpenEMS( [Sim_Path '/' Sim_CSX], FDTD, CSX );
    %------------------------------RDZENIE/WATKI--------------------------------%
    RunOpenEMS( Sim_Path, Sim_CSX ); %dopisz parametr '--numThreads=liczba_watkow', domyslnie openEMS wybierze sam
    %---------------------------------------------------------------------------%

    %% Post-Processing
    f = linspace( 0, f_max, 1601 );
    port = calcPort( port, Sim_Path, f, 'RefImpedance', 50);

    s31 = port{3}.uf.ref./ port{1}.uf.inc;
    s431=(port{3}.uf.ref-port{4}.uf.ref)./port{1}.uf.inc;

    s31_dB_av = mean(20*log10(abs(s31)));
    s431_dB_av = mean(20*log10(abs(s431)));
    diff_processing_gain=s31_dB_av-s431_dB_av;
    %================================================================================%

    % Zapis do pliku
    fprintf(fid, '%f,%f,%f,%f,%f\n', d, s, sh, s431_dB_av, diff_processing_gain);

    % Wymuszenie natychmiastowego zapisu na fizyczny dysk twardy
    fflush(fid);
end

fclose(fid);
disp(['Gotowe! Paczka nr ', num2str(batch_number), ' zakończona. Wyniki w: ', filename]);
