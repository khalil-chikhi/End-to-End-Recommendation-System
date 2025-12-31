import pandas as pd

def load_data():
    events = pd.read_csv("data/raw/events.csv")
    items = pd.read_csv("data/raw/item_properties.csv")
    categories = pd.read_csv("data/raw/category_tree.csv")
    return events, items, categories

def clean_events(events):
    events['timestamp'] = pd.to_datetime(events['timestamp'], unit='s')
    events = events.dropna(subset=['visitorid', 'itemid', 'event'])
    return events

def main():
    events, items, categories = load_data()
    events = clean_events(events)
    print(events.head())

if __name__ == "__main__":
    main()
