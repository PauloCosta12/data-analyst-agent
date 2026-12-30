# data-analyst-agent

Agent conversationnel d'analyse de données, construit avec le [Mistral Agents SDK](https://docs.mistral.ai/studio/agents/getting-started/quickstart) (`mistralai-agents` 1.2.1, modèle `mistral-medium-latest`) et destiné à un déploiement géré sur Mistral Cloud.

## Comment ça marche

1. Vous collez un **lien Google Drive vers un CSV** et une question en langage naturel.
2. L'agent utilise le connecteur **`google_drive_mcp`**, au nom de l'utilisateur de session (OBO), pour retrouver et exporter le fichier.
3. Des **outils fixes** calculent tout en Python (pandas), **sans exécution de code arbitraire** :
   - `load_dataset` : charge le CSV et retourne un `dataset_id`, le nombre de lignes, les colonnes et un aperçu ;
   - `describe_columns` : types, valeurs nulles, uniques, stats par colonne ;
   - `filter_rows` : filtre des lignes (eq, neq, gt, gte, lt, lte, contains) ;
   - `aggregate_by_group` : agrégats par groupe (count, sum, mean, min, max, median, std).
4. La **session durable** se souvient du dataset et de la conversation : les questions de suivi réutilisent le même `dataset_id`.

Tous les chiffres des réponses sont calculés par les outils, jamais inventés par le modèle.

## Interaction

- **Vibe Code Web** : lien de chat fourni au déploiement.
- **CLI** : `mistral agents chat data-analyst-agent`.
- **Par programme** : `agents.Agent.load_from(agent_name="data-analyst-agent")`.

## Développement

```bash
uv run pytest tests/     # tests unitaires des outils
mistral agents chat      # chat local avec l'agent
mistral agents deploy    # déploiement géré (depuis un commit poussé)
```

## Limites connues

- Les datasets chargés sont stockés dans le stockage temporaire du worker (`/tmp/data-analyst-agent/datasets`) : si la session est reprise sur un autre worker, recharger le fichier avec `load_dataset`.
- Les CSV très volumineux peuvent être tronqués par l'export du connecteur Drive.
- Pas d'exécution de code arbitraire : les demandes hors périmètre des quatre outils sont refusées.
