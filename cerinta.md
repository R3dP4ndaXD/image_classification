# Învăţare Automată

## 1. Introducere/Descriere Generală

Scopul este acela de a implementa un flux complet de analiză și procesare pentru rezolvarea unor sarcini de clasificare de imagini utilizând rețele neurale pentru consolidarea înțelegerii antrenării, testării, analizei şi îmbunătățirii modelelor. 

---

## 2. Cerinţe

### 2.1 Partea 1 - Clasificare de imagini

În această prima parte veți rezolva două sarcini de clasificare de imagini, folosind două seturi de date furnizate, și veți analiza dificultățile specifice antrenării modelelor pentru date vizuale, explorând strategii de îmbunătățire a performanței în regimuri diferite de date. 

Pentru problemele de clasificare veți folosi următoarele seturi de date: 

* **Imagebits**: imaginile au rezoluția de 96x96 pixeli, color (RGB). Setul conține 10 clase: airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck. Sunt disponibile 800 de imagini de antrenare şi 500 de imagini de test per clasă (8.000 antrenare, 5.000 test în total). 


* **Land patches**: un set de date bazat pe imagini satelitare, proiectat pentru clasificarea utilizării şi acoperirii terenului (land use / land cover). Imaginile au rezoluția de 64x64 pixeli și sunt disponibile în varianta RGB (3 canale). Setul conţine 10.000 de imagini etichetate şi distribuite în 10 clase: Annual Crop, Forest, Herbaceous Vegetation, Highway, Industrial, Pasture, Residential, River, SeaLake, PermanentCrop. 



#### Explorarea datelor

Pentru fiecare set de date realizați o scurtă analiză care să includă (dar nu este limitată la): echilibrul claselor, variabilitatea intra- şi inter-clasă (e.g., analiză calitativă prin vizualizarea unor exemple din fiecare clasă), particularități relevante pentru antrenare. 

#### Antrenarea de rețele neurale

Pentru sarcinile propuse implementați și antrenați cel puțin două tipuri de arhitecturi: 

* arhitectura de tip **MLP** (Multi-Layer Perceptron)  


* arhitectura de tip **CNN** (Convolutional Neural Networks) 



Explorați modalități de îmbunătățire a performanței, având în vedere că aceasta este influențată nu doar de arhitectură, ci și de alegerea hiperparametrilor (e.g., optimizator, learning rate, batch size, regularizare), folosirea de straturi de normalizare (ex. BatchNorm), de straturi de tip pooling, tehnicile de augmentare folosite etc. 

Pentru augmentări, puteți urmări indicaţii şi exemple din documentația bibliotecii **Albumentations** pentru task-ul de clasificare de imagini, fiind o bibliotecă ce înglobează multe tipuri de augmentări (atât standard, cât și specializate) pentru lucrul cu date vizuale. 

**ATENȚIE:** În raportul final trebuie să dați o justificare fiecărei alegeri arhitecturale, de augmentare sau de optimizare făcute. Altfel spus, trebuie să spuneți ce problemă avea antrenarea voastră, care v-a făcut să schimbați arhitectura, augmentările folosite, sau configurația optimizatorului. 


Pentru augmentări, arătați pe același grafic rezultatele curbelor de loss sau performanță, rezultate în urma folosirii vs. nefolosirii augmentărilor în cauză. 

În vederea îmbunătățirii performanței pentru setul de date cu suport redus (Land patches) pentru clasele de interes, puteți investiga dacă pornirea de la o inițializare diferită de una aleatorie este de ajutor. În acest sens, urmăriți tutoriale care vă indică procedura generală de fine-tuning (e.g. acest tutorial din PyTorch), și explorați fine-tuning-ul reţelei antrenate de voi de la setul de date Imagebits la cel cu Land patches. De ținut cont că pentru fine-tuning-ul unui model de la un set de date la altul, rezoluția imaginilor de intrare trebuie să fie identică. 

 
**ATENȚIE:** În rezolvarea sarcinilor propuse nu este permisă folosirea de backbone-uri pre-antrenate pe seturi de date externe! 


### 2.2 Evaluarea modelelor

Raportul final trebuie să includă următoarele: 

* Pentru fiecare model antrenat trebuie raportat setup-ul de antrenare: descrierea arhitecturii utilizate; detalierea configuraţiei, incluzând cel puțin: optimizatorul folosit, learning rate (şi eventual scheduler), dimensiunea batch-urilor, numărul de epoci de antrenare, metodele de regularizare, precum şi orice alți hiperparametri relevanți utilizați. 


* Prezentați curbele de loss pentru antrenare şi validare pe același grafic, iar separat, pe un alt grafic, curbele pentru cel puţin o metrică relevantă pentru task, tot pentru antrenare şi validare. 


* Realizați un tabel în care liniile reprezintă configuraţiile arhitecturale și de optimizare, iar coloanele includ metricele de performanță (e.g., acuratețe, F1). 


* Creați matricea de confuzie corespunzătoare clasificării realizate, cel puțin pentru cea mai bună configurație asociată unui tip de arhitectură. 



---

## 3. Predarea Temei

Tema va fi încărcată pe Moodle însoțită de un raport sub formă de fişier PDF, care include: 

* Vizualizări şi diagrame relevante. 


* Raportarea completă a evaluării rețelelor antrenate. 


* Toate rezultatele, cantitative şi calitative, trebuie însoțite de interpretări și analiză în text (e.g., care este influența arhitecturii, cât de puternic este impactul hiperparametrilor asupra performanţei, care sunt clasele cu cele mai bune predicții). 


* Textul trebuie să includă toate elementele necesare reproducerii setup-ului experimental (e.g., tipuri de augmentări, proceduri de antrenare, valori ale hiperparametrilor). 