# Raport: Clasificare de Imagini

## 1. Introducere

Scopul acestui proiect este implementarea și analiza unui flux complet de învățare automată pentru sarcini de clasificare a imaginilor. Proiectul vizează înțelegerea aprofundată a etapelor de antrenare, testare și optimizare a rețelelor neurale, precum și adaptarea acestora la dificultățile specifice diferitelor seturi de date.

Au fost abordate două sarcini distincte de clasificare:
1.  **Imagebits**: Clasificarea imaginilor generice (obiecte naturale și artificiale) în 10 clase, utilizând un set de date standard.
2.  **Land Patches**: Clasificarea imaginilor satelitare pentru determinarea tipului de acoperire a terenului (land use/land cover), o sarcină ce implică provocări specifice legate de textura și rezoluția redusă a imaginilor.

Abordarea a inclus implementarea de la zero a unor arhitecturi de rețele neurale (MLP și CNN), explorarea tehnicilor de augmentare a datelor folosind biblioteca `Albumentations` și optimizarea hiperparametrilor pentru maximizarea performanței. De asemenea, a fost investigată eficacitatea transfer learning-ului pentru setul de date Land Patches.

## 2. Analiza Datelor (Data Exploration)

### 2.1 Setul de Date Imagebits

Setul de date **Imagebits** conține imagini color (RGB) cu rezoluția de 96x96 pixeli, împărțite în 10 clase distincte: *airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck*.

*   **Statistici**: Setul cuprinde 8.000 de imagini de antrenare și 5.000 de imagini de testare (800 train / 500 test per clasă).
*   **Balansul Claselor**: Clasele sunt perfect echilibrate, ceea ce simplifică antrenarea inițială, eliminând necesitatea unor tehnici de re-eșantionare sau a unor funcții de cost ponderate.
    
    ![Distribuția claselor Imagebits](./results/imagebits_class_balance.png)

*   **Variabilitate**: Imaginile prezintă o variabilitate intra-clasă moderată (diverse unghiuri, fundaluri), dar clasele sunt semantic distincte (variabilitate inter-clasă mare), ceea ce facilitează separabilitatea.
    
    ![Exemple Imagebits](./results/imagebits_samples.png)

### 2.2 Setul de Date Land Patches

Setul **Land Patches** este derivat din imagini satelitare și este destinat clasificării tipurilor de teren. Imaginile au o rezoluție mai mică, de 64x64 pixeli (RGB), și sunt distribuite în 10 clase: *Annual Crop, Forest, Herbaceous Vegetation, Highway, Industrial, Pasture, Residential, River, SeaLake, PermanentCrop*.

*   **Statistici**: Setul conține în total 10.000 de imagini.
*   **Particularități**: Spre deosebire de Imagebits, unde obiectul de interes este de obicei central, imaginile satelitare se bazează pe texturi și modele repetitive.
*   **Dificultăți**: Rezoluția redusă (64x64) și similaritatea vizuală între anumite clase (de exemplu, *Forest* vs. *Herbaceous Vegetation* sau *Annual Crop* vs. *Permanent Crop*) ridică probleme de clasificare mai complexe.

    ![Exemple Land Patches](./results/land_patches_samples.png)

*   **Variabilitate Intra-Clasă**: Un factor critic este diversitatea vizuală din interiorul aceleiași clase. De exemplu, clasa *River* poate conține râuri drepte, șerpuite, sau cu diverse culori ale apei/malurilor. Aceasta impune modelului necesitatea de a învăța reprezentări abstracte, nu doar memorarea unor șabloane fixe.

    ![Variabilitate Land Patches](./results/land_patches_intraclass_variability.png)

### 2.3 Procesare Preliminară

Înainte de antrenare, s-a efectuat o analiză a valorilor pixelilor pentru a calcula normalizarea optimă. Pentru fiecare dataset in parte s-au calculat media și deviația standard specifice setului de antrenare pentru a normaliza intrările rețelelor, facilitând convergența rapidă a modelelor.

## 3. Metodologie

### 3.1 Arhitecturi Neurale
Implementarea nu a utilizat backbone-uri pre-antrenate externe, ci arhitecturi construite de la zero pentru a demonstra înțelegerea procesului de feature extraction.

*   **MLP (Multi-Layer Perceptron)**: O rețea complet conectată, utilizată ca punct de referință (baseline).
    *   **Structură**: Intrare (flattened) -> [Linear(512) -> BatchNorm -> ReLU -> Dropout(0.5)] -> [Linear(256) -> BatchNorm -> ReLU -> Dropout(0.5)] -> Clasificator Linear.
    *   **Componente**: Fiecare bloc utilizează `BatchNorm1d` pentru stabilizarea distribuției activărilor și `Dropout` cu probabilitatea de 0.5 pentru regularizare puternică.
    *   **Limitări**: Ignoră structura spațială a pixelilor, tratând imaginea ca un vector 1D lung.

*   **DeepConvNet (CNN)**: O arhitectură convoluțională personalizată, inspirată de ResNet.
    *   **Intrare**: Un strat convoluțional inițial cu kernel 7x7 (`stride=2`, `padding=3`) reduce rapid dimensiunea spațială (de la 96x96 la 48x48) și extrage trăsături de nivel jos.
    *   **Structură**: Trei stagii ("Layers") cu adâncime a canalelor progresivă (64 -> 128 -> 256 canale). Fiecare stagiu conține 3 blocuri reziduale.
    *   **Blocul "Bottleneck"**: Utilizează secvența Conv 1x1 (reduce dimensiunea) -> Conv 3x3 (procesare spațială) -> Conv 1x1 (expandează dimensiunea). Conexiunile reziduale (skip connections) permit fluxul gradientului.
    *   **Downsampling**: Se realizează prin convoluții cu `stride=2` la începutul stagiilor 2 și 3.
    *   **Justificare**: Această arhitectură balansează adâncimea (permisă de conexiunile reziduale) cu eficiența computațională (blocuri bottleneck).

*   **CustomSEResNet (Squeeze-and-Excitation ResNet)**: O îmbunătățire a arhitecturii ResNet clasice, care a obținut cele mai bune rezultate.
    *   **Mecanismul SE**: Introduce blocuri "Squeeze-and-Excitation" care recalibrează dinamic importanța fiecărui canal. Rețeaua învață să acorde o pondere mai mare trăsăturilor relevante și să le suprime pe cele irelevante ("channel attention").
    *   **Structură**: Similară cu ResNet, dar cu blocuri SEBasicBlock (Conv -> BN -> ReLU -> Conv -> BN -> SE -> Add -> ReLU).
    *   **Optimizare pentru 96x96**: Spre deosebire de ResNet-18 standard care începe cu un kernel 7x7 și MaxPooling agresiv, acest model folosește un kernel inițial 3x3 (`stride=1`) fără MaxPooling imediat. Aceasta păstrează rezoluția spațială crucială pentru imaginile mici (96x96 sau 64x64), evitând pierderea prematură a detaliilor fine.
    *   **Performanță**: Datorită atenției pe canale și prezervării rezoluției, acest model a depășit semnificativ MLP și DeepConvNet.

### 3.2 Strategii de Augmentare
S-a utilizat biblioteca **Albumentations** pentru a genera variații sintetice ale datelor de antrenare, crescând robustețea modelului.

1.  **Pentru Imagebits** (obiecte naturale):
    *   **Geometrice**: *HorizontalFlip*, *Affine* (translații +/- 10%, scalări 0.9-1.1, rotații +/- 15 grade).
    *   **Regularizare**: *CoarseDropout* (elimină patch-uri dreptunghiulare, simulând ocluzii), *GaussNoise* (zgomot gaussian).
    *   **Culoare/Claritate**: *RandomBrightnessContrast* sau *HueSaturationValue* (variabilitate cromatică), *CLAHE* sau *Sharpen* (accentuarea detaliilor locale).

2.  **Pentru Land Patches** (imagini satelitare):
    *   **Simetrii Complete**: *D4* (toate cele 8 simetrii: rotații 90/180/270 + flip-uri), *Transpose*. Esențial pentru date satelitare unde orientarea nu contează.
    *   **Condiții Atmosferice**: *RandomFog* sau *RandomShadow* (simulare nori/umbre).
    *   **Blur/Distorsiuni**: *GaussianBlur*, *OpticalDistortion*, *RGBShift*, *CLAHE* (pentru contrast local).
    *   **Justificare**: Augmentările pentru Land Patches sunt mult mai agresive pe partea geometrică (simetrii) și se concentrează pe invarianța la condiții de iluminare și atmosferice specifică teledetecției.

### 3.3 Setup Experimental
*   **Optimizator**: S-a folosit optimizatorul **Adam** (`lr=0.001`, `weight_decay=1e-4`), preferat pentru convergența sa rapidă și adaptabilitatea la gradienți sparși.
*   **Scheduler**: **CosineAnnealingLR** a fost utilizat pentru a scădea rata de învățare după o curbă cosinusoidală pe parcursul celor 50 de epoci. Aceasta permite explorarea rapidă la început și ajustarea fină ("settling") în minimele locale bune spre finalul antrenării.
*   **Fine-tuning**: Pentru setul Land Patches, s-a experimentat preluarea modelului DeepConvNet/SEResNet antrenat pe Imagebits. S-a comparat fine-tuning-ul complet (toți parametrii antrenabili) cu varianta "frozen encoder" (doar clasificatorul antrenat). Rezultatele au arătat că varianta "frozen" nu este suficientă (acuratețe ~48%), indicând că trăsăturile de nivel înalt învățate pe Imagebits nu sunt direct transferabile la texturi satelitare fără adaptare. Varianta cu fine-tuning complet a oferit cele mai bune rezultate.

## 4. Experimente și Rezultate

### 4.1 Evaluare Imagebits
Pe setul de date **Imagebits**, experimentele au evidențiat importanța critică a augmentării datelor pentru a preveni overfitting-ul și superioritatea arhitecturilor moderne (SEResNet).

#### 4.1.1 Arhitecturi și Augmentare
Mai jos este prezentat un tabel comparativ detaliat cu impactul augmentărilor. Vizualizarea grafică a diferențelor între cu și fără augmentare este prezentată în figura de mai jos.

![Imagebits Augmentation Comparison](./results/imagebits/imagebits_augmentation_comparison.png)

| Model | Cu Augmentare (Test) | Fără Augmentare (Test) | Îmbunătățire |
| :--- | :--- | :--- | :--- |
| **CustomSEResNet** | **83.82%** | 74.24% | **+9.58%** |
| DeepConvNet_bn | 73.52% | 62.64% | +10.88% |
| MLP | 49.82% | 43.72% | +6.10% |
| DeepConvNet_no_bn | 55.74% | 52.3% | +3.44% |

#### 4.1.2 Curbe de Antrenare
Analiza detaliată a procesului de antrenare pentru toate arhitecturile testate.

**1. MLP (Multi-Layer Perceptron)**
*   **Fără Augmentare**: Overfitting extrem de rapid. Loss-ul pe antrenare scade spre 0, dar pe validare crește constant (learning curves divergente).
    ![MLP No Aug](./results/imagebits/training_curves/mlp_no_aug_imagebits_training_curves.png)
*   **Cu Augmentare**: Augmentarea întârzie overfitting-ul și reduce gap-ul, dar capacitatea limitată a modelului (lipsa convoluțiilor) împiedică atingerea unei acurateți ridicate.
    ![MLP Aug](./results/imagebits/training_curves/mlp_aug_imagebits_training_curves.png)

**2. DeepConvNet (CNN)**
*   **Referință (BatchNorm + Augmentare)**: Convergență stabilă și generalizare bună.
    ![DeepConvNet BN Aug](./results/imagebits/training_curves/deepconvnet_bn_aug_imagebits_training_curves.png)
*   **Impactul Augmentare (BatchNorm, Fără Aug)**: Modelul memorează datele (train acc 100%), dar validarea stagnează la ~62%.
    ![DeepConvNet BN No Aug](./results/imagebits/training_curves/deepconvnet_bn_no_aug_imagebits_training_curves.png)
*   **Impactul BatchNorm (Augmentare, dar fără BN)**: Antrenarea este mai instabilă și mai lentă, iar performanța finală este mult mai slabă (~55% vs 73% cu BN), demonstrând importanța normalizării interne.
    ![DeepConvNet No BN Aug](./results/imagebits/training_curves/deepconvnet_no_bn_aug_imagebits_training_curves.png)
*   **Impactul BatchNorm și Augmentare (Fără BN, Fără Aug)**: Performanță similară cu cazul precedent, dar cu o divergență și mai rapidă a loss-ului.
    ![DeepConvNet No BN No Aug](./results/imagebits/training_curves/deepconvnet_no_bn_no_aug_imagebits_training_curves.png)

**3. CustomSEResNet (State-of-the-Art)**
*   **Cu Augmentare**: Cea mai bună dinamică. Loss-ul scade constant, iar curbele de acuratețe train/val rămân relativ apropiate.
    ![SEResNet Aug](./results/imagebits/training_curves/seresnet_aug_imagebits_training_curves.png)
*   **Fără Augmentare**: Deși suferă de overfitting, arhitectura superioară îi permite să atingă o acuratețe rezonabilă (74%) – mai bună decât DeepConvNet augmentat.
    ![SEResNet No Aug](./results/imagebits/training_curves/seresnet_no_aug_imagebits_training_curves.png)

#### 4.1.3 Analiză per Clasă și Confuzii
Performanța detaliată pe fiecare clasă dezvăluie unde modelele întâmpină dificultăți.

![Imagebits Class Accuracy](./results/imagebits/imagebits_class_accuracy.png)

Cel mai bun model (SEResNet) excelează la clasele cu structură rigidă (mașini, avioane) și are cele mai mari probleme la clasele de animale (*cat* - 68.8%, *dog* - 70.8%), care sunt vizual similare și deformabile. DeepConvNet fără augmentare suferă o degradare majoră pe clasele dificile (*cat*: 52.8% -> 49.2%, *dog*: 52.0% -> 46.8%), demonstrând că augmentarea ajută la generalizarea pe trăsături mai fine.

Matricile de confuzie confirmă aceste observații, arătând confuzii frecvente între *cat* și *dog*.
![Imagebits Confuzie](./results/imagebits/imagebits_confusion_matrices.png)
![Imagebits Comparatie Modele](./results/imagebits/imagebits_model_comparison_grid.png)

### 4.2 Evaluare Land Patches
Pe setul Land Patches, analiza este extinsă pentru a include impactul augmentărilor și comparația detaliată fine-tuning vs scratch.

#### 4.2.1 Impactul Augmentărilor
Similar cu Imagebits, am analizat efectul augmentărilor asupra performanței. Rezultatele sunt mixte și depind puternic de arhitectură, sugerând că unele modele (SEResNet) pot suferi de pe urma augmentărilor prea agresive sau a instabilității antrenării de la zero pe acest set.

![Land Patches Augmentation Comparison](./results/land_patches/land_patches_augmentation_comparison.png)

| Model | Cu Augmentare (Test) | Fără Augmentare (Test) | Îmbunătățire |
| :--- | :--- | :--- | :--- |
| DeepConvNet (BN) | 84.73% | 79.00% | +5.73% |
| MLP | 59.41% | 58.39% | +1.03% |
| **CustomSEResNet*** | 88.73% | 91.07% | -2.34% |

*\*Notă: Pentru SEResNet antrenat de la zero, augmentarea a părut să dăuneze performanței, deși rămâne un rezultat competitiv. Aceasta contrastează cu efectul benefic clar al fine-tuning-ului.*

#### 4.2.2 Fine-tuning vs Scratch
Utilizarea unui model pre-antrenat a adus beneficii semnificative pentru stabilitatea și performanța SEResNet.

![Land Patches Fine-tune Comparison](./results/land_patches/land_patches_finetune_vs_scratch.png)

| Model | Fine-tuned (Test) | From Scratch (Test) | Îmbunătățire |
| :--- | :--- | :--- | :--- |
| deepconvnet_bn_no_aug | 79.0% | 84.63% | -5.63% |
| deepconvnet_bn_aug | 83.84% | 84.73% | -0.89% |
| seresnet_no_aug | 89.26% | 91.07% | -1.81% |
| **seresnet_aug** | **92.56%** | 88.73% | **+3.83%** |

**Analiză Detaliată**:
*   **SEResNet + Augmentare**: Aceasta este singura configurație unde fine-tuning-ul a adus un avantaj clar și semnificativ (+3.83%), atingând recordul absolut al proiectului (**92.56%**). Mecanismul de atenție (SE) și adâncimea rețelei au permis probabil reutilizarea eficientă a filtrelor de nivel jos formate pe Imagebits, în timp ce augmentarea a prevenit distrugerea acestora în timpul adaptării.
*   **DeepConvNet (Negative Transfer)**: Surprinzător, pentru arhitectura DeepConvNet, antrenarea de la zero (Scratch) a fost sistematic mai bună decât fine-tuning-ul. Acuratețea scade cu ~0.9% (cu aug) și ~5.6% (fără aug) la fine-tuning. Aceasta sugerează un fenomen de "negative transfer": trăsăturile învățate pe Imagebits (obiecte centrale) au fost o inițializare mai proastă pentru texturi satelitare decât inițializarea aleatoare. Fiind o rețea mai simplă, DeepConvNet s-a adaptat mai greu dintr-un minim local străin.
*   **Impactul Augmentării la Fine-tuning**: Se observă că fine-tuning-ul fără augmentare suferă cel mai mult. Augmentarea funcționează ca un regularizator care permite modelului pre-antrenat să "exploreze" mai bine noul spațiu, reducând penalizarea de transfer (gap-ul scade de la -5.6% la -0.9% pentru DeepConvNet).

#### 4.2.3 Curbe de Antrenare
Analiza detaliată a dinamicii de antrenare pentru toate configurațiile testate pe Land Patches.

**1. Fine-tuning: Impactul Augmentării**
*   **CustomSEResNet**: Varianta cu augmentare este cea mai stabilă și performantă. Fără augmentare, modelul "învață" prea repede (overfitting), plafonându-se la o eroare mai mare pe validare.
    ![SEResNet Aug FT](./results/land_patches/training_curves/seresnet_aug_finetune_land_patches_training_curves.png)
    ![SEResNet No Aug FT](./results/land_patches/training_curves/seresnet_no_aug_finetune_land_patches_training_curves.png)
*   **DeepConvNet**: Similar, augmentarea reduce gap-ul dintre train și validare. Totuși, performanța globală este sub cea a antrenării de la zero, confirmând transferul negativ.
    ![DeepConvNet Aug FT](./results/land_patches/training_curves/deepconvnet_bn_aug_finetune_land_patches_training_curves.png)
    ![DeepConvNet No Aug FT](./results/land_patches/training_curves/deepconvnet_bn_no_aug_finetune_land_patches_training_curves.png)

**2. Antrenare de la Zero (Scratch)**
*   **CustomSEResNet**: Deși arhitectura este puternică, antrenarea de la zero este instabilă. Varianta cu augmentare a suferit de o convergență greoaie în unele rulări, în timp ce varianta fără augmentare a intrat mai rapid în overfitting.
    ![SEResNet Aug Scratch](./results/land_patches/training_curves/seresnet_aug_land_patches_training_curves.png)
    ![SEResNet No Aug Scratch](./results/land_patches/training_curves/seresnet_no_aug_land_patches_training_curves.png)
*   **DeepConvNet**: Cel mai robust model pentru antrenarea de la zero. Augmentarea ajută vizibil la reducerea overfitting-ului (gap mai mic între curbe) comparativ cu varianta fără augmentare.
    ![DeepConvNet Aug Scratch](./results/land_patches/training_curves/deepconvnet_bn_aug_land_patches_training_curves.png)
    ![DeepConvNet No Aug Scratch](./results/land_patches/training_curves/deepconvnet_bn_no_aug_land_patches_training_curves.png)
*   **MLP**: Dificultăți majore de generalizare. Varianta fără augmentare intră în overfitting (memorează datele, train acc > 80% vs test ~58%), în timp ce varianta cu augmentare suferă de underfitting (nu poate învăța eficient trăsăturile transformate), rămânând la o performanță modestă (~59%).
    ![MLP Aug Scratch](./results/land_patches/training_curves/mlp_aug_land_patches_training_curves.png)
    ![MLP No Aug Scratch](./results/land_patches/training_curves/mlp_no_aug_land_patches_training_curves.png)

#### 4.2.4 Analiză per Clasă și Confuzii
Distribuția acurateții pe clasele de teren:

![Land Patches Class Accuracy](./results/land_patches/land_patches_class_accuracy.png)

| Model | Crop | Forest | Herb | Hwy | Ind | Past | Perm | Res | River | Lake | Avg |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SEResNet (Aug FT)** | **92.4** | **99.3** | **86.3** | **85.1** | **94.1** | **93.7** | **88.0** | **97.0** | **90.9** | **98.7** | **92.6** |
| SEResNet (NoAug Scratch) | 76.57 | 0.14 | 19.57 | 29.71 | 1.29 | 41.14 | 46.29 | 82.14 | 48.0 | 99.43 | 44.41 |
| DeepConvNet (Aug FT) | 81.4 | 94.7 | 73.9 | 66.6 | 91.3 | 89.0 | 73.0 | 96.1 | 76.4 | 96.0 | 83.8 |
| DeepConvNet (NoAug FT) | 81.7 | 95.3 | 67.3 | 52.0 | 87.1 | 85.7 | 60.9 | 91.1 | 70.4 | 98.4 | 79.0 |

*(Legendă: Crop=AnnualCrop, Herb=HerbaceousVegetation, Hwy=Highway, Ind=Industrial, Past=Pasture, Perm=PermanentCrop, Res=Residential, Lake=SeaLake, FT=Fine-Tuned)*

SEResNet cu fine-tuning demonstrează o robustețe incredibilă, atingând peste 98% la clasele distincte (*Forest*, *SeaLake*) și menținând peste 85% la clasele dificile. Se observă că modelele antrenate de la zero (Scratch) au avut dificultăți majore în a învăța anumite clase (de ex. *Forest* pentru SEResNet Scratch: 0.14%), sugerând o inițializare nefericită sau dificultăți de optimizare, problemă rezolvată complet prin fine-tuning.

![Land Patches Confuzie](./results/land_patches/land_patches_confusion_matrices.png)



Din matricele de confuzie, potem extrage următoarele concluzii esențiale:

1. **Compararea Arhitecturilor (MLP vs. CNN):**
* **MLP (`mlp_aug`, `mlp_no_aug`):** Performanța este vizibil cea mai slabă. Matricea este "zgomotoasă" (multe valori în afara diagonalei principale). Modelul confundă frecvent clasele cu texturi similare (ex: *River* este confundat des cu *Highway* sau *Forest*). Aceasta demonstrează limitarea MLP de a capta relațiile spațiale necesare pentru interpretarea imaginilor satelitare.
* **CNN (`deepconvnet`, `seresnet`):** Trecerea la rețele convoluționale aduce o îmbunătățire drastică. Diagonalele devin mult mai pronunțate (albastru închis), indicând o acuratețe net superioară.


2. **Dificultăți Specifice Claselor (Clusterul Verde):**
* Se observă o confuzie persistentă între clasele de vegetație: **HerbaceousVegetation**, **Pasture**, **PermanentCrop** și **AnnualCrop**.
* Chiar și la modelele bune, modelul ezită între *HerbaceousVegetation* și *PermanentCrop*. Acest lucru este normal, deoarece diferențele vizuale sunt subtile (tipuri de culturi/iarbă), iar rezoluția de 64x64 pixeli limitează detaliile fine.


3. **Impactul Augmentării (`_aug` vs `_no_aug`):**
* La modelele **DeepConvNet**, varianta cu augmentare (`_aug`) curăță matricea. De exemplu, confuziile clasei *Residential* scad.
* Augmentarea ajută modelul să generalizeze mai bine la variații de orientare sau iluminare, specifice imaginilor satelitare.


4. **Impactul Fine-tuning-ului (`_finetune`):**
* Modelele cu sufixul `_finetune` (în special `seresnet_aug_finetune`) au cele mai curate diagonale.
* **Campionul:** Modelul **`seresnet_aug_finetune`** este cel mai performant. Clase precum *Forest* sau *SeaLake* sunt clasificate aproape perfect.


![Land Patches Comparatie Modele](./results/land_patches/land_patches_model_comparison_grid.png)

## 5. Concluzii

În cadrul acestui proiect am analizat performanța diverselor arhitecturi neurale pe două sarcini distincte.

1.  **Arhitectura contează**: Trecerea de la MLP la CNN (DeepConvNet) a adus un salt major de performanță. Integrarea mecanismelor de atenție (SEResNet) și optimizarea pentru rezoluții mici (kernel 3x3) a rafinat și mai mult rezultatele, SEResNet fiind câștigătorul clar în ambele scenarii.
2.  **Rolul Augmentării**: Esențială pentru Imagebits, augmentarea a avut un efect mixt pe Land Patches. În timp ce a ajutat regularizarea (DeepConvNet, Fine-tuning), ea a putut destabiliza antrenarea de la zero a modelelor complexe pe acest set de date specific.
3.  **Transfer Learning Nuanțat**: Transferul de cunoștințe nu este garantat. Am observat fenomenul de "negative transfer" la DeepConvNet, unde rețeaua antrenată pe obiecte s-a adaptat mai greu la texturi decât una inițializată aleator. Totuși, combinația dintre un model puternic (SEResNet) și fine-tuning complet cu augmentare a produs cel mai bun rezultat (**92.56%**), demonstrând că un regim de antrenare corect poate depăși barierele dintre domenii.

Tema a demonstrat că un model bine arhitecturat (SEResNet) și o strategie corectă de antrenare (fine-tuning complet cu augmentări) pot rezolva cu succes probleme de clasificare dificile.
