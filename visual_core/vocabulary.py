"""Finite English open-vocabulary groups; keep localization separate from tags.

Prompts are deliberately concrete and bounded. These are candidate labels,
not a guarantee that every visible object belongs to one of these categories.
"""

import re

# First four groups cover everyday situations without COCO's person-heavy bias.
# Extra groups and accessory crops are used by higher budgets.
GROUPS = (
    (
        "architecture_art",
        {
            "object.art.mural": ("wall mural", "mural", "wall painting"),
            "object.art.graffiti": ("graffiti", "street art"),
            "object.art.painting": ("painting", "framed painting"),
            "object.structure.brick_wall": ("brick wall",),
            "object.structure.building": ("building",),
            "object.structure.window": ("window",),
            "object.structure.door": ("door",),
            "object.structure.fence": ("fence",),
            "object.structure.stairs": ("stairs",),
        },
    ),
    (
        "wearables_audio",
        {
            "object.electronics.headphones": ("headphones", "earphones", "headset"),
            "object.accessory.sunglasses": ("sunglasses", "sun glasses"),
            "object.accessory.eyeglasses": ("eyeglasses", "glasses"),
            "object.accessory.hat": ("hat", "cap"),
            "object.accessory.wristwatch": ("wristwatch", "watch"),
            "object.accessory.necklace": ("necklace",),
            "object.accessory.bracelet": ("bracelet",),
            "object.accessory.earrings": ("earrings", "earring"),
            "object.accessory.shoes": ("shoes", "shoe"),
            "object.electronics.microphone": ("microphone",),
        },
    ),
    (
        "nature",
        {
            "object.nature.tree": ("tree",),
            "object.nature.foliage": ("foliage", "leaves"),
            "object.nature.bush": ("bush", "shrub"),
            "object.nature.grass": ("grass",),
            "object.extra.flower": ("flower",),
            "object.nature.rock": ("rock",),
            "object.nature.mushroom": ("mushroom",),
            "object.nature.insect": ("insect",),
            "object.animal.bird": ("bird",),
        },
    ),
    (
        "everyday",
        {
            "object.electronics.speaker": ("speaker", "loudspeaker"),
            "object.electronics.turntable": ("turntable", "record player"),
            "object.electronics.audio_mixer": ("audio mixer", "mixing console"),
            "object.electronics.camera": ("camera",),
            "object.household.lamp": ("lamp",),
            "object.household.plate": ("plate",),
            "object.household.cup": ("mug", "cup"),
            "object.household.candle": ("candle",),
            "object.household.picture_frame": ("picture frame",),
            "object.accessory.helmet": ("helmet",),
        },
    ),
    (
        "work_technology",
        {
            "object.extra.server_rack": ("server rack",),
            "object.extra.network_switch": ("network switch",),
            "object.extra.piano": ("piano",),
            "object.electronics.monitor": ("computer monitor", "monitor"),
            "object.electronics.cable": ("cable",),
            "object.electronics.printer": ("printer",),
            "object.tool.hammer": ("hammer",),
            "object.tool.screwdriver": ("screwdriver",),
            "object.tool.drill": ("drill",),
            "object.art.guitar": ("guitar",),
        },
    ),
    (
        "outdoors_travel",
        {
            "object.structure.bridge": ("bridge",),
            "object.structure.road_sign": ("road sign",),
            "object.structure.lighthouse": ("lighthouse",),
            "object.structure.tent": ("tent",),
            "object.vehicle.tractor": ("tractor",),
            "object.vehicle.scooter": ("scooter",),
            "object.nature.waterfall": ("waterfall",),
            "object.sports.skates": ("skates",),
            "object.sports.basketball_hoop": ("basketball hoop",),
            "object.household.trash_can": ("trash can", "bin"),
        },
    ),
    (
        "public_space_infrastructure",
        {
            "object.household.standing_fan": (
                "standing fan",
                "pedestal fan",
                "electric fan",
                "fan",
            ),
            "object.structure.canopy": ("event canopy", "canopy", "market canopy"),
            "object.structure.tower": ("tower", "clock tower"),
            "object.structure.awning": ("awning",),
            "object.structure.stage": ("stage",),
            "object.structure.market_stall": ("market stall",),
            "object.structure.street_lamp": ("street lamp", "streetlight"),
            "object.structure.barrier": ("crowd barrier", "barrier"),
            "object.structure.scaffolding": ("scaffolding",),
            "object.structure.bollard": ("bollard",),
        },
    ),
)

# The global semantic model reports these as unlocalized material hypotheses.
MATERIALS = {
    "material.surface.brick": "brick masonry or exposed brickwork",
    "material.surface.stone": "stone masonry or exposed stone",
    "material.surface.wood": "wooden surface",
    "material.surface.concrete": "concrete surface",
    "material.surface.metal": "metal surface",
    "material.surface.glass": "glass surface",
    "material.surface.fabric": "fabric or textile",
    "material.surface.plaster": "plastered wall",
    "material.surface.asphalt": "asphalt surface",
}

# Supplementary searchable concept bank. SigLIP ranks each image against
# these candidates and only the most promising phrases are grounded.
# This is image-conditioned retrieval, not unrestricted caption generation.
DISCOVERY = {
    f"object.{group}.{label.replace(' ', '_')}": (label,)
    for group, labels in {
        "clothing": (
            "jacket",
            "shirt",
            "t shirt",
            "dress",
            "trousers",
            "jeans",
            "shorts",
            "hoodie",
            "coat",
            "sweater",
            "sock",
            "glove",
            "button",
            "zipper",
            "collar",
            "shoe lace",
        ),
        "accessory": (
            "ring",
            "handbag strap",
            "lanyard",
            "key",
            "wallet",
            "earbuds",
            "buckle",
            "badge",
            "hair clip",
            "hair band",
        ),
        "structure": (
            "column",
            "arch",
            "balcony",
            "roof",
            "railing",
            "brick",
            "beam",
            "ceiling",
            "floor tile",
            "skylight",
        ),
        "nature": (
            "tree trunk",
            "branch",
            "twig",
            "leaf",
            "pine cone",
            "fern",
            "pond",
            "sand",
            "pebble",
            "seashell",
        ),
        "electronics": (
            "earbud case",
            "power adapter",
            "usb connector",
            "circuit board",
            "hard drive",
            "router",
            "headphone cable",
            "game controller",
            "amplifier",
            "tripod",
            "power outlet",
        ),
        "vehicle": (
            "wheel",
            "tire",
            "steering wheel",
            "license plate",
            "car mirror",
            "headlight",
            "car door",
            "bicycle chain",
        ),
        "household": (
            "desk",
            "shelf",
            "cabinet",
            "drawer",
            "towel",
            "curtain",
            "pillow",
            "blanket",
            "carpet",
            "tablecloth",
            "mirror",
            "cutting board",
            "kettle",
            "pan",
            "pot",
            "jar",
            "can",
        ),
        "food": (
            "bread",
            "cheese",
            "pasta",
            "salad",
            "cookie",
            "grapes",
            "strawberry",
            "coffee",
            "beer glass",
            "lemon",
        ),
        "tool": (
            "pliers",
            "wrench",
            "tape measure",
            "paint brush",
            "saw",
            "soldering iron",
            "adhesive tape",
            "extension cord",
        ),
        "art": (
            "sculpture",
            "statue",
            "poster",
            "canvas",
            "signboard",
            "sticker",
            "logo",
            "symbol",
            "drawing",
        ),
        "animal": ("wing", "feather", "animal paw", "animal tail", "beak"),
        "sports": ("dumbbell", "exercise mat", "goal net", "boxing glove"),
    }.items()
    for label in labels
}

DEFAULT_PASSES = 12
MAX_PASSES = 12
DISCOVERY_LIMIT = 8


def literal_label(text):
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


ALIASES = {
    literal_label(alias): category
    for group in [*(group for _, group in GROUPS), DISCOVERY]
    for category, aliases in group.items()
    for alias in aliases
}


def prompts(group):
    # A primary phrase per category avoids redundant prompts confusing DINO.
    return tuple(aliases[0] for aliases in group.values())


def canonical_label(label, group):
    """Match only literal known aliases in the requested group.

    Never convert ambiguous concatenated phrases or unknown labels into a
    nearby concept; they are discarded from curated results.
    """
    category = ALIASES.get(literal_label(label))
    return category if category in group else None
