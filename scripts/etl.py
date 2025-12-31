import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine
import os
from dotenv import load_dotenv

RAW_PATH = Path("data/raw")
PROCESSED_PATH = Path("data/processed")

EVENT_WEIGHTS = {
    "view": 1,
    "addtocart": 2,
    "transaction": 3
}

def load_raw_data():
    events = pd.read_csv(RAW_PATH / "events.csv")

    item_props_1 = pd.read_csv(RAW_PATH / "item_properties_part1.csv")
    item_props_2 = pd.read_csv(RAW_PATH / "item_properties_part2.csv")

    item_properties = pd.concat(
        [item_props_1, item_props_2],
        ignore_index=True
    )

    categories = pd.read_csv(RAW_PATH / "category_tree.csv")

    return events, item_properties, categories


def clean_events(events: pd.DataFrame) -> pd.DataFrame:
    events = events.dropna(subset=["visitorid", "itemid", "event"])
    events["timestamp"] = pd.to_datetime(events["timestamp"], unit="ms")
    events["event"] = events["event"].str.lower()
    return events

def clean_item_properties(item_properties: pd.DataFrame) -> pd.DataFrame:
    item_properties["timestamp"] = pd.to_datetime(
        item_properties["timestamp"], unit="ms"
    )

    item_properties = (
        item_properties.sort_values("timestamp")
        .groupby(["itemid", "property"], as_index=False)
        .last()
    )

    item_properties.rename(
        columns={
            "itemid": "item_id",
            "value": "property_value"
        },
        inplace=True
    )

    return item_properties

def create_transactions(events: pd.DataFrame) -> pd.DataFrame:
    transactions = events[events["event"] == "transaction"].copy()
    transactions = transactions[["visitorid", "itemid", "timestamp"]]
    transactions.rename(
        columns={
            "visitorid": "user_id",
            "itemid": "item_id"
        },
        inplace=True
    )
    return transactions


def create_user_item_interactions(events: pd.DataFrame) -> pd.DataFrame:
    events["interaction_strength"] = events["event"].map(EVENT_WEIGHTS)

    interactions = (
        events.groupby(["visitorid", "itemid"], as_index=False)
        .agg({"interaction_strength": "max"})
        .rename(columns={
            "visitorid": "user_id",
            "itemid": "item_id"
        })
    )

    return interactions


load_dotenv()  

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

engine = create_engine(
    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

def save_to_postgres(events, transactions, interactions, item_properties):
    events.to_sql("events_clean", engine, if_exists="replace", index=False)
    transactions.to_sql("transactions", engine, if_exists="replace", index=False)
    interactions.to_sql("user_item_interactions", engine, if_exists="replace", index=False)
    item_properties.to_sql("item_properties", engine, if_exists="replace", index=False)

    print("Data loaded into PostgreSQL successfully.")

def main():
    events, item_properties, categories = load_raw_data()
    events = clean_events(events)
    item_properties = clean_item_properties(item_properties)

    transactions = create_transactions(events)
    interactions = create_user_item_interactions(events)

    save_to_postgres(events, transactions, interactions, item_properties)


if __name__ == "__main__":
    main()
