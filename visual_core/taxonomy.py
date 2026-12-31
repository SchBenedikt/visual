"""Stable taxonomy IDs; legacy query aliases are retained for indexed libraries."""

import re

from .vocabulary import DISCOVERY, GROUPS, MATERIALS

VERSION = "2"
# Grouped by semantic category, not by an arbitrary model label.
_GROUPS = {
    "scene.nature": "beach:Strand|mountain:Berg|forest:Wald|lake:See|river:Fluss|ocean:Ozean|desert:Wüste|countryside:Landschaft|garden:Garten|ski_resort:Skigebiet",
    "scene.urban": "city:Stadt|village:Dorf|street:Straße|airport:Flughafen|train_station:Bahnhof|railway:Eisenbahn|stadium:Stadion|construction_site:Baustelle",
    "scene.indoor": "school:Schule|classroom:Klassenzimmer|university:Universität|office:Büro|server_room:Serverraum|data_center:Rechenzentrum|restaurant:Restaurant|hotel:Hotel|museum:Museum|church:Kirche|castle:Schloss|library:Bibliothek|kitchen:Küche|living_room:Wohnzimmer|sports_hall:Sporthalle|concert_hall:Konzerthalle|swimming_pool:Schwimmbad|industrial_facility:Industrieanlage",
    "activity.sport": "running:Laufen|walking:Gehen|swimming:Schwimmen|skiing:Skifahren|cycling:Radfahren|hiking:Wandern|playing_football:Fußballspielen|martial_arts:Kampfsport|dancing:Tanzen",
    "activity.daily": "playing_piano:Klavierspielen|cooking:Kochen|eating:Essen|reading:Lesen|working:Arbeiten|studying:Lernen|driving:Autofahren|gardening:Gartenarbeit|taking_photographs:Fotografieren",
    "event.context": "birthday:Geburtstag|wedding:Hochzeit|graduation:Abschlussfeier|conference:Konferenz|concert:Konzert|festival:Festival|sports_competition:Sportwettkampf|school_event:Schulveranstaltung|christmas:Weihnachten|new_years_eve:Silvester|exhibition:Ausstellung",
    "attribute.environment": "sunrise:Sonnenaufgang|sunset:Sonnenuntergang|daytime:Tag|nighttime:Nacht|snow:Schnee|rain:Regen|fog:Nebel|clouds:Wolken|clear_sky:Klarer_Himmel|water:Wasser|vegetation:Vegetation|autumn_foliage:Herbstlaub|artificial_lighting:Kunstlicht|natural_lighting:Tageslicht|indoor:Innenraum|outdoor:Außenbereich",
    "attribute.media": "black_and_white:Schwarzweiß|portrait:Porträt|landscape:Landschaftsbild|panorama:Panorama|screenshot:Bildschirmfoto|illustration:Illustration|drawing:Zeichnung|document:Dokument|diagram:Diagramm",
    "object.extra": "server_rack:Serverschrank|network_switch:Netzwerkswitch|piano:Klavier|building:Gebäude|flower:Blume|computer:Computer|tool:Werkzeug|document:Dokument",
}
CATEGORIES = {}
for group, members in _GROUPS.items():
    for member in members.split("|"):
        label, german = member.split(":")
        CATEGORIES[f"{group}.{label}"] = {
            "en": label.replace("_", " "),
            "de": german.replace("_", " "),
            "parent": group,
        }

_OBJECT_GROUPS = {
    "vehicle": "bicycle car motorcycle airplane bus train truck boat",
    "animal": "bird cat dog horse sheep cow elephant bear zebra giraffe",
    "electronics": "tv laptop mouse remote keyboard cell_phone",
    "food": "banana apple sandwich orange broccoli carrot hot_dog pizza donut cake",
    "furniture": "chair couch potted_plant bed dining_table toilet",
    "sports": "frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket",
    "household": "bottle wine_glass cup fork knife spoon bowl microwave oven toaster sink refrigerator clock vase scissors teddy_bear hair_drier toothbrush",
    "accessory": "backpack umbrella handbag tie suitcase",
}
for group, labels in _OBJECT_GROUPS.items():
    for label in labels.split():
        CATEGORIES[f"object.{group}.{label}"] = {
            "en": label.replace("_", " "),
            "de": label.replace("_", " "),
            "parent": f"object.{group}",
        }
_DE = {
    "car": "Auto",
    "dog": "Hund",
    "cat": "Katze",
    "person": "Person",
    "bicycle": "Fahrrad",
    "laptop": "Laptop",
    "book": "Buch",
    "chair": "Stuhl",
    "bird": "Vogel",
    "cell_phone": "Mobiltelefon",
    "truck": "Lastwagen",
    "train": "Zug",
    "horse": "Pferd",
    "boat": "Boot",
    "tree": "Baum",
    "apple": "Apfel",
    "couch": "Sofa",
    "bottle": "Flasche",
}
for k, v in CATEGORIES.items():
    v["de"] = _DE.get(k.split(".")[-1], v["de"])
for label in (
    "person",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "book",
):
    CATEGORIES["object.other." + label.replace(" ", "_")] = {
        "en": label,
        "de": _DE.get(label, label),
        "parent": "object.other",
    }


# Preserve legacy IDs and aliases; add curated English IDs without changing
# previously stored categories or the multilingual semantic query path.
for group in [*(group for _, group in GROUPS), DISCOVERY]:
    for key, aliases in group.items():
        CATEGORIES.setdefault(
            key,
            {
                "en": aliases[0],
                "de": aliases[0],
                "parent": key.rsplit(".", 1)[0],
            },
        )
for key, phrase in MATERIALS.items():
    CATEGORIES[key] = {
        "en": phrase,
        "de": phrase,
        "parent": key.rsplit(".", 1)[0],
    }


def object_id(label):
    label = {
        "motorbike": "motorcycle",
        "aeroplane": "airplane",
        "sofa": "couch",
        "pottedplant": "potted plant",
        "diningtable": "dining table",
        "tvmonitor": "tv",
    }.get(label.lower(), label)
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    matches = [k for k in CATEGORIES if k.startswith("object.") and k.endswith("." + slug)]
    return matches[0] if matches else "object.other." + slug


def prompt(category):
    word = CATEGORIES[category]["en"]
    if category.startswith("activity."):
        return f"a photo of someone {word}."
    if category.startswith("event."):
        return f"a photo showing a {word} event."
    return f"a photo showing {word}."


def normalize_query(text):
    """Only exact known aliases are expanded to their English model prompt.
    Arbitrary multilingual text passes through without pretending to translate it.
    """
    cleaned = text.strip().casefold()
    for key, v in CATEGORIES.items():
        if cleaned in {v["de"].casefold(), v["en"].casefold()}:
            return v["en"]
    return text
