# TomatoCare AI

Projet de Master Intelligence Artificielle, Faculté des Sciences Semlalia de Marrakech. Anas BOUZBOUZ et Amine AIT SALEH, sous l’encadrement de la Pr. Hajar MOUSANNIF.

Le modèle MobileNetV2 à onze classes retenu à l’époque 12 de l’ajustement fin atteint **87,55 % d’exactitude interne** et **83,72 % de F1 macro**. La perte de validation est de **0,3539**. Le test verrouillé contient **1 547 prédictions correctes sur 1 767**.

## Notebook principal

Ouvrir **notebooks/01_DA.ipynb** dans VS Code ou Jupyter et choisir **Python (TomatoCare AI)** ou l’interpréteur de .venv du projet. Les étapes sont écrites directement dans les cellules. Le dossier contient les 32 535 images originales, les 131 images externes et leurs métadonnées, le manifeste utilisé lors de l’entraînement et le modèle final. Les effectifs verrouillés sont de 14 141 images d’entraînement, 1 767 de validation et 1 767 de test.

~~~powershell
py -3.14 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name tomatocare --display-name 'Python (TomatoCare AI)'
~~~

Ces commandes permettent de recréer l’environnement sur Windows x64 avec Python 3.14. Si le lanceur py est absent, utiliser le chemin de l’interpréteur Python 3.14 installé pour la première commande. Après un transfert, recréer .venv et son noyau dans le dossier de destination. RUN_TRAINING et RUN_EXPORT sont désactivés par défaut. RUN_AUDIT permet de recalculer l’audit sans écrire dans le manifeste. Le mode de consultation charge le poids livré et recalcule les prédictions et métriques du test interne. Les historiques d’entraînement et les scores de référence de calibration proviennent de l’expérience originale préservée dans TomatoCare_AI_Final. Ces lectures laissent les fichiers scientifiques intacts.

## Lancer Flask

~~~powershell
& .\.venv\Scripts\python.exe -B app.py --host 127.0.0.1 --port 5000
~~~

Ouvrir http://127.0.0.1:5000/. Sur un PC et un téléphone connectés au même réseau Wi-Fi privé, remplacer 127.0.0.1 par l’IPv4 Wi-Fi du PC pour accéder à l’application depuis le téléphone. L’interface garde le Top‑3, l’envoi de photos, Grad‑CAM et les fiches agricoles. Le rejet expérimental utilise par défaut le score 1 − entropie normalisée et rejette sous le seuil calibré de 0,41943264642135514. TOMATOCARE_REJECTION accepte msp pour changer de méthode ou off pour désactiver le rejet.

## Fichiers essentiels

| Emplacement | Rôle |
| --- | --- |
| app.py et gradcam.py | Inference Flask, validation de l’upload et explication visuelle |
| models/tomato_mobilenetv2.keras | Modèle entraîné au format Keras |
| data/ | Manifeste, classes, métriques de l’interface et fiches agricoles |
| dataset/ | Archive d’entraînement et benchmark externe documenté |
| notebooks/01_DA.ipynb | Parcours unique, de l’audit au déploiement |
| results/ | Mesures, historiques, scores archivés et figures authentiques |
| templates/ et static/ | Interface existante, avec le nom unique TomatoCare AI |
| report/ et presentation/ | Emplacements des livrables académiques |

## Réentraînement

Le notebook contient le prétraitement, l’augmentation et les deux phases d’entraînement. Le fichier ImageNet embarqué sous models/initialization/ sert uniquement à initialiser un nouveau backbone. L’application utilise le seul checkpoint entraîné, models/tomato_mobilenetv2.keras. L’activation volontaire de RUN_TRAINING écrit dans un répertoire d’expérience distinct.

## Limites et attributions

Le benchmark de développement trouve la classe saine en premier choix sur 1 feuille confirmée sur 10. Les diagnostics de maladie publiés restent exploratoires. Le seuil d’entropie rejette 19/44 images hors périmètre et retient 12/20 feuilles de tomate sur le test externe. L’application sert à une démonstration académique. Les performances en parcelle restent à établir.

Les [références agricoles](data/diseases.json) et la [provenance des photos externes](dataset/real_world_test/provenance.csv) sont fournies. Vérifier les droits avant toute redistribution de l’archive d’entraînement. Git a servi au suivi du projet. Codex a assisté le développement et la documentation.
