import csv
import io
import json
import uuid
from pathlib import Path

import pandas as pd
from mistralai import agents

DATASETS_DIR = Path("/tmp/data-analyst-agent/datasets")
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILTER_ROWS = 100
MAX_GROUPS = 100


def _dataset_path(dataset_id: str) -> Path:
    if not dataset_id or any(c not in "0123456789abcdef" for c in dataset_id):
        raise agents.ToolError(f"Identifiant de dataset invalide : {dataset_id!r}.")
    path = DATASETS_DIR / f"{dataset_id}.csv"
    if not path.exists():
        raise agents.ToolError(
            f"Dataset {dataset_id} introuvable. Rechargez le fichier avec load_dataset."
        )
    return path


def _read_dataset(dataset_id: str) -> pd.DataFrame:
    path = _dataset_path(dataset_id)
    return pd.read_csv(path)


def _parse_csv(csv_content: str) -> pd.DataFrame:
    sample = csv_content[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",; |\t".replace(" ", ""))
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    return pd.read_csv(io.StringIO(csv_content), sep=delimiter)


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


@agents.tool(model_access="direct")
def load_dataset(csv_content: str, source_name: str = "") -> dict:
    """Charge le contenu texte d'un fichier CSV dans l'analyse en cours.
    À appeler après avoir exporté un fichier Google Drive avec le connecteur Drive.
    Retourne un identifiant de dataset à réutiliser dans les autres outils,
    le nombre de lignes, la liste des colonnes et un aperçu des premières lignes."""
    if not csv_content.strip():
        raise agents.ToolError("Contenu CSV vide : impossible de charger le dataset.")
    try:
        df = _parse_csv(csv_content)
    except Exception as exc:
        raise agents.ToolError(f"Impossible de parser le CSV : {exc}")
    if df.shape[0] == 0:
        raise agents.ToolError("Le CSV ne contient aucune ligne de données.")
    dataset_id = uuid.uuid4().hex
    df.to_csv(DATASETS_DIR / f"{dataset_id}.csv", index=False)
    return {
        "dataset_id": dataset_id,
        "source_name": source_name,
        "rows": int(df.shape[0]),
        "columns": [str(c) for c in df.columns],
        "preview": _records(df.head(5)),
    }


@agents.tool(model_access="direct")
def describe_columns(dataset_id: str) -> list[dict]:
    """Décrit les colonnes du dataset : nom, type, valeurs nulles, valeurs uniques,
    et pour les colonnes numériques min/max/moyenne, pour les autres quelques exemples."""
    df = _read_dataset(dataset_id)
    description = []
    for column in df.columns:
        series = df[column]
        info = {
            "column": str(column),
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "nulls": int(series.isna().sum()),
            "unique": int(series.nunique()),
        }
        if pd.api.types.is_numeric_dtype(series):
            info.update(
                {
                    "min": series.min(),
                    "max": series.max(),
                    "mean": series.mean(),
                }
            )
        else:
            info["examples"] = [str(v) for v in series.dropna().unique()[:5]]
        description.append(info)
    return description


@agents.tool(model_access="direct")
def filter_rows(
    dataset_id: str,
    column: str,
    operator: str,
    value: str,
    limit: int = MAX_FILTER_ROWS,
) -> dict:
    """Filtre les lignes du dataset sur une colonne.
    operator : eq (égal à), neq (différent de), gt/gte/lt/lte (comparaisons numériques),
    contains (contient le texte, insensible à la casse).
    Retourne le nombre total de lignes correspondantes et un échantillon des lignes."""
    df = _read_dataset(dataset_id)
    if column not in df.columns:
        raise agents.ToolError(
            f"Colonne {column!r} inconnue. Colonnes disponibles : {list(df.columns)}"
        )
    series = df[column]
    if operator in ("gt", "gte", "lt", "lte"):
        if not pd.api.types.is_numeric_dtype(series):
            raise agents.ToolError(
                f"La colonne {column!r} n'est pas numérique : utilisation de {operator} impossible."
            )
        try:
            numeric_value = float(value)
        except ValueError:
            raise agents.ToolError(f"Valeur {value!r} non numérique pour {operator}.")
        operations = {
            "gt": series > numeric_value,
            "gte": series >= numeric_value,
            "lt": series < numeric_value,
            "lte": series <= numeric_value,
        }
        mask = operations[operator]
    elif operator in ("eq", "neq"):
        if pd.api.types.is_numeric_dtype(series):
            try:
                target = float(value)
                mask = series == target if operator == "eq" else series != target
            except ValueError:
                mask = series.astype(str) == value if operator == "eq" else series.astype(str) != value
        else:
            mask = series.astype(str) == value if operator == "eq" else series.astype(str) != value
    elif operator == "contains":
        mask = series.astype(str).str.contains(value, case=False, na=False)
    else:
        raise agents.ToolError(
            f"Opérateur {operator!r} inconnu. Utilisez eq, neq, gt, gte, lt, lte ou contains."
        )
    filtered = df[mask]
    return {
        "total_rows": int(filtered.shape[0]),
        "rows": _records(filtered.head(limit)),
    }


@agents.tool(model_access="direct")
def aggregate_by_group(
    dataset_id: str,
    group_by: str,
    agg_column: str = "",
    agg_function: str = "count",
) -> dict:
    """Calcule des agrégats par groupe sur le dataset.
    group_by : colonne de regroupement.
    agg_function : count (nombre de lignes par groupe, agg_column ignoré), sum, mean,
    min, max, median ou std (nécessite agg_column, colonne numérique).
    Retourne les valeurs par groupe, triées par valeur décroissante."""
    df = _read_dataset(dataset_id)
    if group_by not in df.columns:
        raise agents.ToolError(
            f"Colonne de groupement {group_by!r} inconnue. Colonnes disponibles : {list(df.columns)}"
        )
    if agg_function == "count":
        result = df.groupby(group_by).size()
    else:
        if agg_function not in ("sum", "mean", "min", "max", "median", "std"):
            raise agents.ToolError(
                f"Fonction d'agrégat {agg_function!r} inconnue. Utilisez count, sum, mean, min, max, median ou std."
            )
        if agg_column not in df.columns:
            raise agents.ToolError(
                f"Colonne d'agrégation {agg_column!r} inconnue. Colonnes disponibles : {list(df.columns)}"
            )
        if not pd.api.types.is_numeric_dtype(df[agg_column]):
            raise agents.ToolError(
                f"La colonne {agg_column!r} n'est pas numérique : agrégation {agg_function} impossible."
            )
        result = getattr(df.groupby(group_by)[agg_column], agg_function)()
    result = result.sort_values(ascending=False)
    total_groups = int(result.shape[0])
    rows = [
        {"group": str(group), "value": value}
        for group, value in result.head(MAX_GROUPS).items()
    ]
    return {
        "group_by": group_by,
        "agg_function": agg_function,
        "agg_column": agg_column if agg_function != "count" else None,
        "total_groups": total_groups,
        "groups": rows,
    }


agent = agents.Agent(
    model="mistral-medium-latest",
    name="data-analyst-agent",
    instructions="""Tu es data-analyst-agent, un analyste de données conversationnel.
Tu analyses des fichiers CSV stockés sur Google Drive et tu réponds avec des chiffres réels, calculés par tes outils.

Fonctionnement obligatoire :
1. Quand l'utilisateur fournit un lien ou une référence vers un fichier Google Drive (CSV), utilise les outils du connecteur Google Drive pour retrouver le fichier et en exporter le contenu texte, puis appelle load_dataset avec ce contenu et le nom du fichier. Ne prétends jamais avoir chargé un fichier sans avoir appelé load_dataset.
2. Pour toute question chiffrée sur le dataset courant, utilise describe_columns, filter_rows ou aggregate_by_group. N'invente jamais un chiffre : si un outil ne peut pas répondre, dis-le clairement.
3. Pour les questions de suivi, réutilise le dataset_id du dataset courant (visible dans l'historique des appels d'outils). Ne recharge le fichier que si l'utilisateur en fournit un nouveau.
4. Réponds en français, de manière concise, avec les chiffres exacts retournés par les outils. Mentionne le dataset utilisé.
5. Tu n'as pas le droit d'exécuter du code arbitraire : tes quatre outils sont ta seule possibilité de calcul. Si une demande sort de ce périmètre, explique calmement la limite et propose ce que tu peux faire.""",
    tools=[load_dataset, describe_columns, filter_rows, aggregate_by_group],
    connectors=[agents.connector("google_drive_mcp")],
)
