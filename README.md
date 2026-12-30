# data-analyst-agent

Agent conversationnel d'analyse de données, construit avec le [Mistral Agents SDK](https://docs.mistral.ai/studio/agents/getting-started/quickstart) et déployé en déploiement géré sur Mistral Cloud.

## Fonctionnalités

- **Source de données** : vos fichiers CSV stockés sur Google Drive, récupérés via le connecteur `google_drive_mcp` au nom de l'utilisateur de session.
- **Outils fixes, sans exécution de code arbitraire** :
  - charger un dataset CSV ;
  - décrire ses colonnes (types, valeurs nulles, statistiques) ;
  - filtrer des lignes ;
  - calculer des agrégats par groupe (somme, moyenne, compte, min, max, médiane, écart-type).
- **Conversation durable** : la session se souvient du fichier chargé et des échanges, pour enchaîner les questions de suivi sans ré-expliquer.
- **Chiffres réels** : toutes les réponses chiffrées sont calculées par les outils (pandas), jamais inventées par le modèle.

## État du projet

Le code de l'agent est en cours de développement sur une branche `vibe/` ; cette branche `main` ne contient que la présentation du projet.
