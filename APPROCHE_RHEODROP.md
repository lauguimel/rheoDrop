# RheoDrop : De l'identification a la mesure des proprietes rheologiques

## Principe fondateur

La morphologie d'un jet genere par instabilite de Rayleigh-Plateau constitue une **empreinte rheologique** du fluide jete. La competition entre forces inertielles, visqueuses et capillaires produit, pour des conditions de jet donnees, une morphologie unique directement liee aux proprietes du fluide (viscosite, densite, tension de surface, elasticite).

RheoDrop propose un changement de paradigme : les proprietes rheologiques ne sont plus **mesurees** (rheometre classique) mais **identifiees** par comparaison de la morphologie du jet a une base de donnees de fluides connus, via des algorithmes d'intelligence artificielle.

---

## Etape 1 -- Preuve de concept : identification de la viscosite sur donnees numeriques (Maitrejean et al. 2022)

### Contexte

- **Fluides** : newtoniens uniquement
- **Propriete identifiee** : viscosite seule (densite et tension de surface constantes)
- **Donnees** : dataset genere numeriquement par simulations Basilisk (CFD axisymetrique, VOF)

### Dataset numerique

- 1 086 jets simules : 181 nombres de Reynolds (Re = 100 a 1000, pas de 5) x 6 amplitudes de stimulation (delta = 0.01 a 0.035)
- 101 interfaces sauvegardees par periode d'oscillation (~110 000 interfaces au total)
- Re = rho.u.R / eta, donc Re encode directement l'inverse de la viscosite

### Deux representations du jet

- **Dataset A** (descripteurs morphologiques) : pour chaque goutte, 6 indicateurs -- barycentre, largeur, hauteur, diametre de Feret, aire, volume
- **Dataset B** (ajustement polynomial) : fit polynomial d'ordre 9 de la forme de chaque goutte h(x) = c0 + c1.x + ... + c9.x^9, plus residus, ordre et bornes du domaine

### Modele

- Deep Neural Network (DNN) sequentiel : 4 couches cachees (64, 128, 128, 64), activation ReLU, optimiseur Adam, MSE
- Regression : predire Re (= 1/viscosite) a partir des descripteurs ou des coefficients de fit
- Evaluation : MAPE moyenne sur 30 runs avec re-shuffling

### Resultats et strategies cles

| Strategie | Dataset A (MAPE) | Dataset B (MAPE) |
|-----------|-----------------|-----------------|
| Regression lineaire | 25.1% | 17.15% |
| DNN complet | 1.11 +/- 0.19% | 0.87 +/- 0.16% |
| + refactorisation du temps (t'=0 au breakup) | 0.78 +/- 0.16% | 0.72 +/- 0.07% |
| Goutte principale seule (drop 1) | 0.79 +/- 0.18% | 0.76 +/- 0.13% |
| Couplage des amplitudes (A') | **0.80 +/- 0.13%** | 1.24 +/- 0.17% |

- Le couplage des amplitudes permet de s'affranchir de l'information temporelle tout en conservant une MAPE < 1%
- Meme avec seulement 1/5 des Reynolds (36 echantillons), la MAPE reste ~1%
- Seuls les descripteurs de la premiere goutte principale suffisent

### Conclusion de l'etape 1

La faisabilite est demontree : un DNN peut identifier la viscosite d'un fluide newtonien avec moins de 1% d'erreur a partir de la morphologie du jet. Mais cette preuve de concept repose sur des donnees numeriques et une seule propriete variable.

---

## Etape 2 -- Extension experimentale : identification de 3 proprietes (Maitrejean, Sauret & Roux, 2025)

### Contexte

- **Fluides** : 10 fluides newtoniens reels (EMKAROX 130/681 a differentes concentrations, PEG, ethanol, eau)
- **Proprietes identifiees** : viscosite dynamique, tension de surface ET densite (les 3 varient simultanement)
- **Donnees** : dataset experimental acquis sur dispositif CIJ industriel (Markem-Imaje)

### Dataset experimental

- Generateur de gouttes CIJ : buse piezoelectrique, camera stroboscopique, eclairage strobe
- 9 amplitudes de stimulation (5V a 45V), 55 images dephasees par amplitude
- ~4 700 observations valides apres segmentation et nettoyage (OpenCV)
- Pour chaque image : image de la premiere goutte + descripteurs numeriques (largeur, hauteur, aire, perimetre des 2 premieres gouttes + amplitude)

### Modele

- **Reseau multi-entrees** : branche CNN (image de la goutte, 155x325 px) + branche Dense (9 valeurs numeriques)
- Fusion des deux branches pour la prediction finale
- Deux approches : classification (quel fluide ?) et regression (quelle valeur de propriete ?)

### Resultats -- Classification

- **Precision de 98.5%** sur le jeu de test
- Confusions mineures uniquement entre fluides a proprietes tres proches
- **Repetabilite parfaite** : 100% de precision sur 3 essais independants de re-jetting d'eau

### Resultats -- Regression

| Propriete | MAPE (test) |
|-----------|-------------|
| Viscosite dynamique | < 1% |
| Densite | < 1% |
| Tension de surface | 1.5% |

### Resultats -- Prediction interpolee (fluide inconnu exclu du training)

- **Densite** : toujours bien predite (MAPE < 1%, sauf ethanol)
- **Viscosite** : erreurs de 10-25% selon les fluides
- **Tension de surface** : resultats mitiges, echec pour l'ethanol (outlier)
- L'approche **Property-Aware** (fournir les 2 autres proprietes connues) reduit la dispersion des predictions

### Conclusion de l'etape 2

La methode fonctionne sur des donnees experimentales reelles et s'etend a 3 proprietes simultanees. La classification est quasi parfaite. La regression sur des fluides connus est excellente. Mais la prediction pour des fluides totalement inconnus reste limitee par la diversite du dataset (10 fluides seulement) et l'approche reste restreinte aux fluides newtoniens.

---

## Etape 3 -- Recherche en cours : embeddings et espace latent pour l'extension non-newtonienne et la mesure

### Motivations

Les limites des etapes precedentes sont claires :

1. **Fluides newtoniens uniquement** : or la plupart des fluides industriels (encres, peintures, biofluides) sont non-newtoniens (rheofluidifiants, viscoelastiques...)
2. **Identification vs mesure** : le modele identifie un fluide parmi un set connu, mais ne mesure pas directement des proprietes continues pour un fluide inconnu
3. **Scalabilite** : avec l'augmentation du nombre de proprietes (viscosite, elasticite, seuil d'ecoulement...) et de leur plage, une approche supervisee directe devient limitee

### Approche proposee : Conditional Beta-VAE

L'idee est de remplacer la regression/classification supervisee par un **apprentissage de representations latentes** (embeddings) qui capturent de maniere non supervisee les facteurs physiques sous-jacents.

#### Architecture

```
Encodeur : [profil de goutte, amplitude] --> mu(8D), logvar(8D)
                                         |
                              z ~ N(mu, sigma)   <-- embedding rheologique
                                         |
Decodeur : [z(8D), amplitude] --> profil reconstruit

Perte = MSE(reconstruction) + beta x KL(N(mu,sigma) || N(0,I))
```

#### Points cles

- **Conditionnement sur l'amplitude** : force l'espace latent a ne capturer que les proprietes intrinseques du fluide, pas les conditions experimentales
- **beta-VAE** : le parametre beta controle le desentrelacement -- a beta eleve, chaque dimension latente tend a capturer un facteur physique independant
- **Profils 1D normalises** : les interfaces 2D des simulations sont transformees en profils r(z) normalises sur 256 points via un algorithme d'extraction avec detection intelligente des discontinuites (pincement, necking)

#### Ce que permet l'espace latent

**Identification elargie** :
- Classifier des fluides non-newtoniens en exploitant la sensibilite de l'instabilite de Rayleigh-Plateau au comportement rheologique complet (et pas seulement a la viscosite au repos)
- Rappel : deux fluides de meme viscosite zero-cisaillement, densite et tension de surface produisent des morphologies de jet radicalement differentes si l'un est rheofluidifiant (demontre dans Maitrejean et al. 2021)

**Mesure continue** :
- L'embedding z (8D) constitue une representation comprimee et debruitee du profil (256D)
- Une regression depuis z vers les proprietes rheologiques est plus robuste que depuis le profil brut : moins de surapprentissage, factorisation des conditions experimentales, interpretabilite
- Permet de predire des proprietes continues pour des fluides jamais vus, pas seulement de classifier parmi des fluides connus

**Interpretabilite** :
- Sonde lineaire (linear probe) : verifier que z encode bien Re (R^2 > 0.9)
- Traversee latente : varier une dimension z_i et observer l'effet sur le profil decode
- Correlations de Spearman : associer chaque dimension latente a une propriete physique

#### Strategies explorees

- 3 architectures : Dense, CNN-1D, CNN-2D
- 3 strategies de donnees : profils bruts, statistiques agregees, profils empiles
- 3 valeurs de beta : 1.0 (standard), 4.0 (compromis), 8.0 (fort desentrelacement)

---

## Cheminement global du projet

```
ETAPE 1 (2022)                    ETAPE 2 (2025)                     ETAPE 3 (en cours)
Preuve de concept                 Validation experimentale           Extension & mesure

  Dataset NUMERIQUE                 Dataset EXPERIMENTAL               Dataset NUM + EXP
  (Basilisk, 1086 jets)             (CIJ Markem-Imaje, 10 fluides)    (simulations + manips)
         |                                   |                                  |
         v                                   v                                  v
  Descripteurs + fits poly          Images + descripteurs              Profils 1D normalises
  (Dataset A & B)                   (CNN + Dense multi-input)          (extraction Smart Gaps)
         |                                   |                                  |
         v                                   v                                  v
  DNN regression                    Classification + Regression        Conditional Beta-VAE
  Re --> viscosite                  eta, sigma, rho                    Espace latent z (8D)
         |                                   |                                  |
         v                                   v                                  v
  1 propriete (eta)                 3 proprietes (newtonien)           N proprietes
  Fluides newtoniens                Fluides newtoniens                 Fluides NON-newtoniens
  Donnees numeriques                Donnees experimentales             Identification + MESURE
  MAPE < 1%                        MAPE < 1.5%                        Via regression sur z
```

---

## References du projet

1. G. Maitrejean, A. Samson, D.C.D. Roux, N. El-Kissi, "Rheological identification of jetted fluid using machine learning", *Physics of Fluids*, 34(9), 2022.
2. G. Maitrejean, A. Samson, D.C.D. Roux, "Dataset of numerically-generated interfaces of Newtonian jets in CIJ regime", *Data in Brief*, 42, 108215, 2022.
3. G. Maitrejean, M. Cousin, F. Truong, V. Verdoot, F. Hugenell, D.C.D. Roux, "Comprehensive experimental dataset on large-amplitude Rayleigh-Plateau instability in continuous InkJet printing regime", *Data in Brief*, 52, 109941, 2024.
4. G. Maitrejean, E. Sauret, D.C.D. Roux, "Artificial intelligence-driven rheological identification via the Rayleigh-Plateau instability", *Physics of Fluids*, 37(8), 2025.
5. Travaux en cours -- Conditional Beta-VAE pour embeddings rheologiques et extension non-newtonienne.
