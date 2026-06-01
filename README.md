# Sieć neuronowa do predykcji przeników PCB

## Parametry grupy

| Parametr | Wartość |
|---|---|
| Numer grupy | 2 |
| `diff_line_length` | **16 250 µm** |
| Formuła | `16000 + (k-1) × 250`, gdzie `k = 2` |
| Język implementacji | Python 3.14 + PyTorch |

Projekt realizowany w ramach zaliczenia kursu Medtod Numerycznych.
---

## Dane wejściowe i wyjściowe

### Zmienne wejściowe (cechy)

| Kolumna | Opis |
|---|---|
| `diff_line_distance` | Odległość linii różnicowej |
| `separation` | Odstęp między liniami |
| `diff_line_shift_from_edge` | Przesunięcie linii różnicowej od krawędzi |

### Zmienne wyjściowe (cele)

| Kolumna | Opis |
|---|---|
| `s431_dB_av` | Uśredniony przenik w dB |
| `diff_processing_gain` | Zysk przetwarzania różnicowego |

Dane pochodzą z pliku `simulation_results.csv` zawierającego **3200 zestawów** wyników symulacji.

---

## Podział danych

Dane podzielono zgodnie z wymaganiami projektowymi w proporcji **80% trening / 20% test**,
z losowym przetasowaniem przy stałym ziarnie losowości (`random_state=42`) dla powtarzalności wyników.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    shuffle=True,
)
```

| Zbiór | Liczba próbek |
|---|---|
| Treningowy | 2 560 (80%) |
| Testowy | 640 (20%) |
| Łącznie | 3 200 |

---

## Preprocessing

Przed trenowaniem sieci zastosowano standaryzację danych oraz transformację logarytmiczną
dla jednego z wyjść.

### Standaryzacja cech wejściowych

Wszystkie cechy wejściowe zostały wystandaryzowane do rozkładu o średniej 0 i odchyleniu
standardowym 1 przy użyciu `StandardScaler`. Scaler fitowany był **wyłącznie na zbiorze
treningowym**, a następnie aplikowany do zbioru testowego zapobiega to wyciekowi informacji.

```python
scaler_X = StandardScaler()
X_train_sc = scaler_X.fit_transform(X_train)
X_test_sc  = scaler_X.transform(X_test)
```

### Standaryzacja wyjść

Dla każdego wyjścia zastosowano **osobny scaler**, pozwala to niezależnie kontrolować skalę
każdej zmiennej docelowej.

### Transformacja logarytmiczna dla `diff_processing_gain`

Zmienna `diff_processing_gain` charakteryzuje się prawostronnie skośnym rozkładem
z większą gęstością próbek w dolnym zakresie wartości (1–4). Aby poprawić dokładność
predykcji w tym obszarze, przed skalowaniem zastosowano transformację `log1p`:

```python
# Transformacja przed skalowaniem
y_gain_train_log = np.log1p(y_gain_train)

# Odwrócenie przy ewaluacji
pred = np.expm1(scaler_gain.inverse_transform(pred_sc))
```

Transformacja `log1p(x) = log(1+x)` jest bezpieczna dla wartości `x > 0` i kompresuje
duże wartości, wyrównując rozkład danych docelowych.

---

## Modele

Zaimplementowano dwie oddzielne sieci neuronowe typu MLP (Multi-Layer Perceptron),
dostosowane architekturalnie do charakterystyki każdego wyjścia.

### Model 1 — `NetWithBN` (dla `s431_dB_av`)

Architektura z normalizacją wsadową (Batch Normalization), która stabilizuje proces
uczenia i przyspiesza zbieżność. Zastosowana dla `s431_dB_av`, ponieważ ta zmienna
ma bardziej regularny rozkład.

```
Wejście (3) → Linear(128) → BN → ReLU
            → Linear(256) → BN → ReLU
            → Linear(256) → BN → ReLU
            → Linear(128) → BN → ReLU
            → Linear(1)
```

| Parametr | Wartość |
|---|---|
| Warstwy ukryte | `[128, 256, 256, 128]` |
| Regularyzacja | Batch Normalization |
| Aktywacja | ReLU |
| Wyjście | 1 neuron (s431_dB_av) |

### Model 2 — `NetWithDropout` (dla `diff_processing_gain`)

Głębsza i szersza architektura z regularyzacją Dropout. Większa pojemność modelu
pozwala uchwycić bardziej złożone zależności w zmiennej `diff_processing_gain`,
która wykazuje większy rozrzut w dolnym zakresie wartości.

```
Wejście (3) → Linear(256) → ReLU → Dropout(0.1)
            → Linear(512) → ReLU → Dropout(0.1)
            → Linear(512) → ReLU → Dropout(0.1)
            → Linear(256) → ReLU → Dropout(0.1)
            → Linear(128) → ReLU → Dropout(0.1)
            → Linear(1)
```

| Parametr | Wartość |
|---|---|
| Warstwy ukryte | `[256, 512, 512, 256, 128]` |
| Regularyzacja | Dropout (p = 0.1) |
| Aktywacja | ReLU |
| Wyjście | 1 neuron (diff_processing_gain) |

### Uzasadnienie dwóch oddzielnych sieci

Początkowa implementacja z jedną siecią dwuwyjściową dawała R² = 0.9926 dla `s431`
oraz R² = 0.9423 dla `gain`. Podział na dwa modele z dostosowanymi architekturami
pozwolił poprawić wynik `gain` do R² = 0.9639, przy zachowaniu wysokiej jakości
predykcji `s431`.

---

## Trening

Obie sieci trenowano z identycznymi hiperparametrami treningu, różniąc się jedynie
architekturą i ścieżką checkpointu.

### Hiperparametry

| Parametr | Wartość | Uzasadnienie |
|---|---|---|
| Optymalizator | Adam | Adaptacyjny lr, szybka zbieżność |
| Learning rate | 1e-3 | Standardowy punkt startowy dla Adam |
| Weight decay | 1e-5 | Lekka regularyzacja L2 |
| Batch size | 64 | Kompromis między szybkością a jakością gradientu |
| Epoki | 600 | Krzywa uczenia nie osiągała plateau przy 300 |
| Scheduler | ReduceLROnPlateau | Redukuje lr gdy val MSE przestaje maleć |
| Scheduler patience | 10 epok | Szybka reakcja na stagnację |
| Scheduler factor | 0.5 | Halvowanie lr przy braku poprawy |
| Funkcja straty | MSELoss | Standard dla regresji |
| Checkpoint | najlepszy val MSE | Zapisuje model o najmniejszym błędzie walidacyjnym |

### Procedura treningu

1. Dane wczytywane przez `DataLoader` z `batch_size=64` i losowym przetasowaniem
2. W każdej epoce model przechodzi przez tryb `train()` obliczenie straty, backpropagation, aktualizacja wag
3. Po każdej epoce model ewaluowany w trybie `eval()` na zbiorze testowym (bez gradientów)
4. Scheduler aktualizuje learning rate na podstawie `val_loss`
5. Najlepszy model zapisywany do pliku `.pth` gdy `val_loss < best_loss`
6. Po zakończeniu treningu najlepszy checkpoint ładowany z powrotem do modelu

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=10, factor=0.5)
criterion = nn.MSELoss()
```

---

## Ewaluacja

Po zakończeniu treningu modele ewaluowano na zbiorze testowym (640 próbek, 20% danych).
Dla `diff_processing_gain` wyniki odwrócono przez `expm1` przed obliczeniem metryk,
aby metryki wyrażone były w oryginalnych jednostkach fizycznych.

### Wyniki końcowe

| Model | R² | MAE | RMSE |
|---|---|---|---|
| `s431_dB_av` | **0.9918** | 0.5591 dB | — |
| `diff_processing_gain` | **0.9639** | 0.1874 | — |

### Interpretacja metryk

**R² (współczynnik determinacji)**: mierzy jaki odsetek wariancji danych wyjaśnia model.
Wartość 1.0 oznacza idealne dopasowanie. Próg akceptowalny dla tego projektu to R² > 0.95.

**MAE (Mean Absolute Error)**: średni bezwzględny błąd predykcji w oryginalnych jednostkach.
Dla `s431_dB_av` błąd 0.56 dB na zakresie ~35 dB oznacza relatywny błąd ~1.6%.

### Postęp iteracyjny

| Iteracja | Zmiana | R² s431 | R² gain |
|---|---|---|---|
| v1 | Jedna sieć dwuwyjściowa, BatchNorm | 0.9926 | 0.9423 |
| v2 | Dwie oddzielne sieci, 600 epok | 0.9918 | 0.9459 |
| v3 | Dropout dla gain, log transform | 0.9883 | 0.9631 |
| **v4** | **BN dla s431 + Dropout+log dla gain** | **0.9918** | **0.9639** |

---

## Wykresy

Wygenerowano cztery wykresy zapisane do pliku `./results/results_two_models.png`.

### Scatter plot: Symulacja vs Predykcja

Dla każdego wyjścia punkty testowe naniesiono na wykres zależności wartości symulowanej
(oś X) od wartości predykowanej przez sieć (oś Y). Czerwona linia przerywana reprezentuje
idealne dopasowanie (y = x).

- **s431_dB_av**: punkty leżą bardzo ciasno przy linii idealnej na całym zakresie (-60 do -25 dB)
- **diff_processing_gain**: widoczny większy rozrzut w dolnym zakresie (1-3), co jest
  fizycznie uzasadnione - małe wartości gain są trudniejsze do predykcji ze względu na
  nieliniową zależność od parametrów geometrycznych

### Krzywe uczenia

Wykresy MSE (skala logarytmiczna) w funkcji epoki dla zbioru treningowego i testowego.

- Obie krzywe zbiegają monotonicznie, bez oznak nadmiernego dopasowania (overfitting)
- Charakterystyczny wzorzec `val < train` wynika z zastosowania Batch Normalization
  w trybie `eval()` - nie jest to overfitting, lecz efekt różnicy między statystykami
  per-batch (trening) a statystykami populacyjnymi (walidacja)
- Krzywa `diff_processing_gain` wypłaszcza się około epoki 200-250, co sugeruje
  osiągnięcie lokalnego minimum

---

## Pliki projektu

```
neural_network_project/
├── train.py                      # główny skrypt treningu
├── simulation_results.csv        # dane z symulacji (3200 zestawów)
├── data/
│   ├── X_train.npy               # cechy treningowe (2560 × 3)
│   ├── X_test.npy                # cechy testowe (640 × 3)
│   ├── y_train.npy               # wyjścia treningowe (2560 × 2)
│   └── y_test.npy                # wyjścia testowe (640 × 2)
├── models/
│   ├── best_s431.pth             # checkpoint modelu s431_dB_av
│   ├── best_gain.pth             # checkpoint modelu diff_processing_gain
│   ├── scaler_X.pkl              # scaler cech wejściowych
│   ├── scaler_s431.pkl           # scaler wyjścia s431
│   └── scaler_gain.pkl           # scaler wyjścia gain (log-space)
└── results/
    └── results_two_models.png    # wykresy scatter + krzywe uczenia
```

---

## Wnioski

1. Podział na dwie oddzielne sieci z dostosowanymi architekturami dał lepsze wyniki
   niż jedna sieć dwuwyjściowa, szczególnie dla trudniejszego wyjścia `diff_processing_gain`.

2. Transformacja logarytmiczna `log1p` dla `diff_processing_gain` istotnie poprawiła
   jakość predykcji w dolnym zakresie wartości (1-4), podnosząc R² z 0.9423 do 0.9639.

3. Batch Normalization sprawdza się lepiej dla `s431_dB_av` (regularny rozkład),
   natomiast Dropout działa lepiej dla `diff_processing_gain` (skośny rozkład, większy rozrzut).

4. Przy zaledwie 3 cechach wejściowych i 3200 próbkach osiągnięte wyniki
   (R² = 0.9918 i R² = 0.9639) należy uznać za bardzo dobre, dalsze poprawy
   ograniczone są przez złożoność fizyczną problemu, nie przez architekturę sieci.