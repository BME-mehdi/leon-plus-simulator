# GPT-DRAFT — notes de lecture

Le document principal est **GPT-DRAFT.tex**. Il reprend la mise en page et les images du rapport original.

## Périmètre de la réécriture

La totalité du fichier original située avant le chapitre 2, y compris le chapitre consacré au CETEMBH et sa conclusion, est conservée **octet pour octet**. `main.tex` et `main.pdf` n'ont pas été modifiés.

Le chapitre 2 a été réécrit en français autour de trois parties :

- contexte médical, mécanique respiratoire, modes ventilatoires et surveillance ;
- formalisation du modèle, traitement du signal respiratoire, architecture, calcul numérique et validation ;
- réseau pneumatique, bilans par espèce, composants, défauts et identification des paramètres.

L'introduction du chapitre, ses objectifs et sa conclusion ont été adaptés. La nouvelle bibliographie contient 14 références avec des liens vers les articles, le jeu de données et les documentations officielles. Le chapitre comprend 18 équations numérotées, cinq tableaux et un schéma fonctionnel.

Les valeurs d'exemple sont présentées comme des calculs illustratifs. Les essais et les extensions proposés ne sont pas présentés comme déjà réalisés. Les limites du prototype sont explicitées, notamment pour les échanges gazeux, le signal d'effort, l'intégration Julia et les performances temporelles.

## Éléments conservés à reprendre ultérieurement

Les parties antérieures au chapitre 2 gardent leurs éventuelles incohérences, conformément à la demande de conservation : introduction générale vide, définition initiale du HITL, transition finale du CETEMBH annonçant un chapitre sur les laboratoires. Le nouveau chapitre précise le statut logiciel du prototype.

Les annexes et les résumés placés après la bibliographie sont repris de l'original et restent à compléter. Les références web ont été consultées en octobre 2026 ; cette date de rédaction du brouillon est distincte de la période du stage indiquée sur la couverture.

## Compilation et vérifications

Depuis le dossier `rapport/`, compiler deux fois avec XeLaTeX :

```bash
xelatex -interaction=nonstopmode -halt-on-error GPT-DRAFT.tex
xelatex -interaction=nonstopmode -halt-on-error GPT-DRAFT.tex
```

Le préambule original utilise `fontspec`, `polyglossia` et la police Arial pour l'arabe. Ces dépendances doivent être disponibles dans l'environnement de compilation.

La conservation du début du document, les environnements LaTeX, les accolades, les références internes, les citations et les chemins des images ont été vérifiés. Aucun compilateur LaTeX n'étant installé dans cet environnement, **le PDF et la mise en page finale n'ont pas été vérifiés**. Il reste notamment à contrôler les sauts de page, les tableaux et les débordements après compilation.
