# Notes de préparation à l'entretien doctoral

> Ce document explique les choix méthodologiques, les résultats clés et prépare aux questions d'un jury de thèse en finance.

---

## 1. Choix méthodologiques expliqués simplement

### Pourquoi le Weight of Evidence (WoE) et l'Information Value (IV) ?

Le WoE est une technique classique du credit scoring bancaire. Pour chaque variable, on découpe les valeurs en tranches (bins), puis on calcule le ratio entre la proportion de bons payeurs et de mauvais payeurs dans chaque tranche. Le résultat est un score en log-odds qui a une interprétation directe : un WoE positif = tranche avec plus de bons payeurs, négatif = plus de mauvais.

L'IV (Information Value) résume le pouvoir prédictif total d'une variable :
- IV < 0.02 : inutile
- 0.02–0.1 : faible
- 0.1–0.3 : moyen
- \> 0.3 : fort

**Pourquoi ce choix ?** C'est le standard industriel dans les banques pour la construction de scorecards. Ça permet d'expliquer à un régulateur exactement pourquoi un client est refusé, variable par variable.

### Pourquoi le KS (Kolmogorov-Smirnov) ?

Le KS mesure la séparation maximale entre la distribution cumulée des bons payeurs et celle des mauvais payeurs. C'est la métrique préférée des risk managers en banque car elle indique à quel point le modèle sépare bien les deux populations. Un KS > 0.3 est considéré comme bon en crédit à la consommation.

**Nos résultats :** KS = 0.389 (logistique) à 0.409 (LightGBM) — très corrects.

### Que signifie l'Equal Opportunity ?

L'equal opportunity (égalité des chances) demande que le taux de vrais positifs soit le même dans chaque groupe. Concrètement : parmi les emprunteurs qui vont réellement faire défaut, le modèle doit en détecter la même proportion chez les thin-file et chez les autres.

La "equalized odds difference" (EOD) mesure l'écart le plus grand entre groupes, en combinant le taux de vrais positifs et le taux de faux positifs. Plus l'EOD est proche de 0, plus le modèle est équitable.

**Nos résultats :** EOD thin-file = 0.092 pour LightGBM (écart modéré), réduit à 0.029 après mitigation.

### Comment lire un graphe SHAP ?

**Summary plot :** Chaque point est un emprunteur. L'axe X montre l'impact de la variable sur la prédiction (droite = pousse vers le défaut). La couleur indique la valeur de la variable (rouge = élevée, bleu = faible). Par exemple, pour EXT_SOURCE_2 : les points bleus (score externe faible) sont à droite (risque accru).

**Waterfall plot :** Montre comment la prédiction d'un emprunteur individuel se construit, variable par variable, à partir de la probabilité de base. Chaque barre ajoute ou retire du risque.

**Dependence plot :** Montre la relation entre la valeur d'une variable (axe X) et son impact SHAP (axe Y). Permet de voir les non-linéarités que le modèle capture.

---

## 2. Résultats clés à retenir par cœur

| Chiffre | Valeur |
|---------|--------|
| Taux de défaut global | 8.07% |
| Emprunteurs thin-file | 14.3% (44,020 sur 307,511) |
| Meilleur AUC global | **0.771** (LightGBM) |
| AUC logistique | 0.754 |
| AUC thin-file (LightGBM) | 0.754 |
| AUC bureau-history (LightGBM) | 0.773 |
| Écart d'AUC thin-file vs bureau | ~1.9 points |
| Taux de faux refus thin-file (LightGBM) | 24.9% (vs 15.7% bureau) |
| DPD thin-file avant mitigation | 0.101 |
| DPD thin-file après ThresholdOptimizer | **0.002** |
| Coût en balanced accuracy de la mitigation | de ~0.77 AUC à 0.70 balanced accuracy |
| Top variable SHAP | EXT_SOURCE_2 |
| Brier LightGBM après calibration | 0.067 |

---

## 3. Dix questions probables du jury et éléments de réponse

### Q1. Pourquoi avoir utilisé les données Home Credit plutôt que des données marocaines ?

**Réponse :** Les données de crédit marocaines ne sont pas publiquement disponibles (secret bancaire, réglementation Bank Al-Maghrib). Home Credit est le jeu de données de référence dans la littérature académique sur le credit scoring, avec 300k+ observations et des variables de données alternatives. Le groupe "thin-file" (14% des emprunteurs sans historique bureau) est un proxy raisonnable pour les PME marocaines qui n'ont pas d'historique auprès de la Centrale des Risques de BAM. Cette approche est standard : Lessmann et al. (2015) et les benchmarks récents utilisent aussi des datasets publics pour comparer les méthodes.

### Q2. Qu'est-ce qui justifie l'utilisation du machine learning plutôt qu'une scorecard classique ?

**Réponse :** Nos résultats montrent un gain de +1.7 point d'AUC (0.754 → 0.771) et surtout un gain plus important sur les thin-file (+2.6 points). Le ML capture des interactions non-linéaires entre variables que la régression logistique ignore. Mais ce gain a un coût : la scorecard logistique est directement interprétable (coefficients, WoE), tandis que le ML nécessite des méthodes post-hoc (SHAP). C'est précisément cet arbitrage performance/interprétabilité/équité qui est au cœur de notre question de recherche.

### Q3. Comment définissez-vous le "thin-file" et est-ce un bon proxy pour les PME ?

**Réponse :** Un emprunteur thin-file est défini comme n'ayant aucune ligne dans `bureau.csv`, c'est-à-dire aucun historique de crédit auprès du bureau d'information. C'est un proxy imparfait mais pertinent : au Maroc, les PME (surtout les TPME) n'ont souvent pas d'historique à la Centrale des Risques, pas de bilan audité, pas de collatéral — exactement comme nos thin-file. La limite est que nos données concernent du crédit à la consommation individuel, pas du crédit PME. L'extrapolation doit rester prudente.

### Q4. Comment interprétez-vous le fait que EXT_SOURCE soit la variable la plus importante ?

**Réponse :** EXT_SOURCE_1/2/3 sont des scores externes fournis par des tiers (probablement des agences de scoring ou des modèles internes de Home Credit). Leur pouvoir prédictif exceptionnel (IV > 0.3) confirme que l'information agrégée de sources multiples est cruciale. Pour les PME marocaines, l'analogie serait les données de paiement mobile (Mobile Money), les factures d'électricité/eau, ou les données de fournisseurs — des "données alternatives" qui pourraient servir de substitut au scoring bancaire traditionnel. L'inconvénient est que ces scores sont des boîtes noires : on ne sait pas comment ils sont construits.

### Q5. Le DPD de 0.10 pour le thin-file, est-ce grave ?

**Réponse :** Un DPD de 0.10 signifie que le taux d'acceptation des thin-file est 10 points de pourcentage inférieur à celui des emprunteurs avec historique (71.3% vs 81.4%). Concrètement, sur 1000 thin-file demandeurs solvables, environ 90 de plus seraient refusés à tort par rapport au groupe avec historique. C'est substantiel et problématique pour l'inclusion financière. D'autant que le taux de faux refus est de 24.9% chez les thin-file (1 bon emprunteur sur 4 est refusé). C'est pourquoi la mitigation est nécessaire.

### Q6. Le ThresholdOptimizer réduit le DPD à 0.002 — mais quel est le coût réel ?

**Réponse :** Le coût se mesure en perte de discrimination globale : la balanced accuracy passe de ~0.77 à 0.70. Cela signifie qu'on accepte plus de mauvais payeurs dans le groupe bureau-history pour équilibrer les taux. En termes bancaires, cela augmente le coût du risque. C'est l'arbitrage fondamental : plus d'équité = plus de pertes attendues. Un régulateur comme BAM devrait définir un seuil acceptable de DPD (ex : < 0.05) et laisser la banque optimiser dans cette contrainte.

### Q7. Pourquoi la calibration est-elle importante ?

**Réponse :** Un modèle bien calibré produit des probabilités qui correspondent aux taux de défaut réels. Si le modèle dit "10% de risque", alors ~10% de ces emprunteurs doivent effectivement faire défaut. Les modèles de gradient boosting sont naturellement mal calibrés (Brier = 0.187) car ils optimisent le classement, pas les probabilités. La calibration isotonique réduit le Brier à 0.067 sans affecter l'AUC. C'est crucial en banque car les probabilités alimentent directement le calcul des provisions (IFRS 9) et du capital réglementaire (Bâle III).

### Q8. En quoi ce travail contribue-t-il à la littérature existante ?

**Réponse :** Trois contributions : (1) nous quantifions précisément l'écart de performance sur les thin-file (~2 points d'AUC, +9pp de faux refus), ce qui n'est pas documenté dans la littérature standard du credit scoring ; (2) nous montrons que le gain du ML est proportionnellement plus grand pour les thin-file (+2.6 AUC) que pour l'ensemble (+1.7 AUC), ce qui justifie l'adoption de l'IA pour l'inclusion financière ; (3) nous mesurons le coût exact de la mitigation d'équité en termes de performance prédictive, ce qui informe directement les décisions réglementaires.

### Q9. Quelles seraient les prochaines étapes si vous aviez accès à des données marocaines ?

**Réponse :** (1) Obtenir des données de la Centrale des Risques de BAM ou d'une banque partenaire, avec un cadre éthique et réglementaire clair. (2) Intégrer de vraies données alternatives : Mobile Money (médiane de 7M de comptes au Maroc), factures de services publics, données de l'Office des Changes pour les PME exportatrices. (3) Tester des modèles plus avancés (TabNet, réseaux de neurones tabulaires) et des méthodes de fairness in-processing (réduction par exponentiated gradient). (4) Évaluer l'impact causal d'un déploiement via un essai contrôlé randomisé avec une banque marocaine.

### Q10. Quelle est la position réglementaire de Bank Al-Maghrib sur l'IA dans le crédit ?

**Réponse :** BAM a publié en 2024 une circulaire sur la gouvernance des modèles de risque qui mentionne explicitement les modèles d'intelligence artificielle. Les principes clés sont : (1) l'explicabilité des décisions de crédit (droit du client à comprendre pourquoi il est refusé — aligné avec notre analyse SHAP) ; (2) la non-discrimination (aligné avec notre analyse Fairlearn) ; (3) la validation indépendante des modèles. Notre projet montre exactement le type d'audit (performance + explainability + fairness) qu'un superviseur devrait exiger avant d'autoriser le déploiement d'un modèle ML dans le crédit aux PME.
