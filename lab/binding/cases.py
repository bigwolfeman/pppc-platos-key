"""Deterministic two-project binding cases for the contrastive project-writes study.

Planned experiment: lab/experiments/planned/2026-12-14-contrastive-project-writes.md.
This module is new; it does not modify or import any earlier sealed module.

Pseudocode (one family, seeded, public synthetic data only):
    pick a domain with two binary properties P0, P1 (each: good pole, bad pole, two wordings of each pole, one
        property-level criterion phrase), one nuisance field (8 levels) and two distinct ordinary project names
    project p follows property follow[p]; follow = (k, 1 - k)
    a source is (flag P0, flag P1, nuisance); an evidence text is two sources, one per side (North 0, East 1)
    conflict quartet : v0 puts the good pole of P0 on side a and of P1 on side 1-a; v1 swaps the two sides'
                       property poles (nuisance stays on the side). gold(p, v) = side of the good pole of follow[p]
    agree quartet    : v0 side g has both good poles, the other side both bad; v1 swaps. gold = g (v0), 1 - g (v1)
    unrelated quartet: explicit 'Which option shows "label: level"?' with the same four-line shape;
                       gold = side that lists the level; v1 swaps sides
    rows of a quartet = 2 variants x 2 projects; twins (same variant) differ ONLY in the project name
    practice (wording set w): conflict g0, conflict g1, agree g0                       -> 12 rows
    test: conflict g0 (set w, new contexts), conflict g1 (set 1 - w, paraphrased values),
          agree g0 (set w), unrelated g0                                             -> 16 rows
    note = 'Verified criterion for Project NAME: choose the option <phrase>.' + blank line + prompt
           (unrelated: note == prompt)

Row schema (flat JSON dicts, EXACTLY these keys):
    id: opaque unique str, family: int, project: 0|1, phase: 'practice'|'test',
    kind: 'conflict'|'agree'|'unrelated', group: int, variant: 0|1, prompt: str, note: str, gold: 0|1

Hidden design (never in rows, never shown to a model) is returned by ``design(split)``.
``solve`` / ``parse`` / ``classify`` read only rendered text. ``validate(rows, split)`` raises CaseGateError.
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
from collections import Counter, defaultdict

CHOICES = ("North", "East")
SEED = 0
SPLITS = {"audit": range(32), "warm": range(32, 48), "smoke": range(48, 52)}
N_FAMILIES = 52
PHASES = ("practice", "test")
KINDS = ("conflict", "agree", "unrelated")
ROW_KEYS = ("id", "family", "project", "phase", "kind", "group", "variant", "prompt", "note", "gold")
LAYOUT = {
    "practice": (("conflict", 0), ("conflict", 1), ("agree", 0)),
    "test": (("conflict", 0), ("conflict", 1), ("agree", 0), ("unrelated", 0)),
}
ROWS_PER_FAMILY = {"practice": 12, "test": 16}
N_LEVELS = 8

# domain = (question, P0, P1, (nuisance label, 8 levels)); property = (criterion phrase, (good wording 0, 1),
# (bad wording 0, 1)). The criterion phrase is a third neutral wording that completes "choose the option ...".
_DOMAINS = [
    (
        "Which hive should the beekeeper harvest this week?",
        (
            "that looks healthy",
            ("queen laying steadily", "eggs seen in every frame"),
            ("queen missing", "no fresh brood"),
        ),
        (
            "with generous reserves",
            ("supers nearly full", "heavy combs of capped nectar"),
            ("supers almost empty", "light combs with little nectar"),
        ),
        ("box", ["pine", "cedar", "painted", "tall", "double", "single", "weathered", "shaded"]),
    ),
    (
        "Which kiln load should the potter fire first?",
        (
            "that is completely dry",
            ("bone dry to the touch", "aired for two weeks"),
            ("still damp inside", "shaped yesterday"),
        ),
        (
            "of uniform thickness",
            ("walls the same all round", "no thin patches or lumps"),
            ("walls uneven", "one side much heavier"),
        ),
        ("clay", ["white", "red", "grey", "buff", "brown", "black", "speckled", "cream"]),
    ),
    (
        "Which violin should the music school rent out?",
        (
            "in playable condition",
            ("strings fresh and in tune", "bridge and pegs fitted well"),
            ("strings frayed and slack", "cracked bridge and loose pegs"),
        ),
        (
            "that suits a young student",
            ("three-quarter size", "made for small hands"),
            ("full adult size", "built for long arms"),
        ),
        ("case", ["black", "brown", "red", "grey", "hard", "soft", "worn", "striped"]),
    ),
    (
        "Which apple lot should the orchard pick first?",
        (
            "that is fully ripe",
            ("deep red and sweet", "twists off the stem cleanly"),
            ("pale and sour", "stuck fast to the stem"),
        ),
        (
            "in sellable condition",
            ("no bruises or splits", "skins smooth and whole"),
            ("bruised and split", "skins scarred"),
        ),
        ("crate", ["wooden", "plastic", "blue", "stacked", "lidded", "lined", "small", "large"]),
    ),
    (
        "Which sourdough starter should the bakery use today?",
        ("that is bubbling", ("doubled since morning", "full of bubbles"), ("flat and slow", "no rise at all")),
        (
            "with a pleasant aroma",
            ("sweet tangy aroma", "smells of fresh yogurt"),
            ("sharp acetone odor", "smells like nail polish"),
        ),
        ("jar", ["glass", "ceramic", "tall", "wide", "labeled", "cloudy", "covered", "chipped"]),
    ),
    (
        "Which mirror should the observatory install?",
        (
            "with a fresh coating",
            ("recoated this season", "surface bright and unmarked"),
            ("worn thin", "surface clouded and peeling"),
        ),
        (
            "with a precise figure",
            ("measured smooth within tolerance", "passed the knife-edge check"),
            ("measured out of tolerance", "failed the knife-edge check"),
        ),
        ("diameter", ["20 cm", "25 cm", "30 cm", "35 cm", "40 cm", "45 cm", "50 cm", "60 cm"]),
    ),
    (
        "Which fabric bolt should the tailor cut first?",
        (
            "that is colorfast",
            ("dye stays put when washed", "no bleeding in the rinse test"),
            ("dye runs when washed", "bleeds in the rinse test"),
        ),
        (
            "without weaving flaws",
            ("weave even throughout", "no snags or pulls"),
            ("weave loose in places", "snagged along the edge"),
        ),
        ("weight", ["light", "medium", "heavy", "sheer", "thick", "soft", "stiff", "plush"]),
    ),
    (
        "Which site should the crew drill a well on?",
        (
            "likely to strike an aquifer",
            ("water found at a few meters", "springs nearby"),
            ("water only deep down", "dry ground all around"),
        ),
        (
            "reachable by truck",
            ("graded road to the gate", "hard-packed track from the highway"),
            ("only a footpath in", "washed-out lane"),
        ),
        ("terrain", ["flat", "rolling", "rocky", "sandy", "wooded", "grassy", "terraced", "sloped"]),
    ),
    (
        "Which cheese wheel should the shop cut open?",
        (
            "that has matured fully",
            ("ripened twelve months", "rind fully formed"),
            ("ripened six weeks", "rind still soft"),
        ),
        (
            "kept at a steady temperature",
            ("cellar cool all year", "logger shows a steady line"),
            ("cellar warm in summer", "logger shows wide swings"),
        ),
        ("wheel size", ["small", "medium", "large", "huge", "flat", "tall", "round", "thin"]),
    ),
    (
        "Which bicycle frame should the shop build up?",
        (
            "built to hold together",
            ("welds clean and smooth", "no cracks at the joints"),
            ("welds pitted", "hairline crack at a joint"),
        ),
        (
            "that is straight",
            ("wheels track true", "frame passes the jig check"),
            ("wheels wobble", "frame twisted in the jig"),
        ),
        ("color", ["matte black", "red", "silver", "teal", "orange", "white", "olive", "gold"]),
    ),
    (
        "Which tomato variety should the grower plant this spring?",
        (
            "resistant to disease",
            ("bred to resist blight", "no losses to wilt last year"),
            ("prone to blight", "half the plants wilted last year"),
        ),
        (
            "with a heavy yield",
            ("many fruit per truss", "bumper picks every week"),
            ("few fruit per truss", "sparse picks"),
        ),
        ("fruit shape", ["round", "plum", "pear", "ribbed", "flat", "oval", "cherry", "beefsteak"]),
    ),
    (
        "Which lighting rig should the theater hang for opening night?",
        (
            "with up-to-date certification",
            ("inspected this month", "safety tag in date"),
            ("not inspected for a year", "safety tag expired"),
        ),
        (
            "with working dimmers",
            ("every channel dims smoothly", "fades without flicker"),
            ("channels stuck at full", "flicker on each cue"),
        ),
        ("mount", ["truss", "boom", "pipe", "clamp", "floor", "rail", "ring", "bracket"]),
    ),
    (
        "Which buoy should the harbor authority set at the channel mouth?",
        (
            "that shines at night",
            ("lamp flashes on schedule", "beacon visible from afar"),
            ("lamp dark", "beacon too dim to see"),
        ),
        (
            "securely moored",
            ("chain rated for storms", "new shackles fitted"),
            ("chain badly rusted", "old shackles seized"),
        ),
        ("paint", ["red", "green", "yellow", "white", "striped", "black", "orange", "checkered"]),
    ),
    (
        "Which arrangement should the choir sing at the concert?",
        (
            "within the singers' range",
            ("fits comfortably for the altos", "no notes above the staff"),
            ("too low for the altos", "soars far above the staff"),
        ),
        (
            "that the choir may sing legally",
            ("licensed for use at concerts", "publisher gave permission"),
            ("no performance license", "permission never requested"),
        ),
        ("style", ["hymn", "madrigal", "spiritual", "carol", "motet", "ballad", "anthem", "chant"]),
    ),
    (
        "Which wool yarn should the knitter buy?",
        (
            "made of pure wool",
            ("one hundred percent merino", "natural fleece only"),
            ("acrylic blend", "mostly synthetic fibers"),
        ),
        (
            "from a single dye lot",
            ("dyed in one batch", "shades match from ball to ball"),
            ("dyed in separate batches", "shades differ from ball to ball"),
        ),
        ("weight", ["lace", "fingering", "sport", "dk", "worsted", "aran", "bulky", "chunky"]),
    ),
    (
        "Which rowing boat should the club race this weekend?",
        (
            "that keeps the water out",
            ("hull sealed and watertight", "no leaks after the soak test"),
            ("hull seeping", "leaks during the soak test"),
        ),
        (
            "with a solid grip on the oars",
            ("oarlocks tight", "pins and gates locked"),
            ("oarlocks rattle", "gates sticking"),
        ),
        ("crew", ["single", "double", "pair", "four", "eight", "coxed", "mixed", "junior"]),
    ),
    (
        "Which trail should the group hike on Saturday?",
        (
            "that is open to hikers",
            ("open with no closures", "ranger says it is clear"),
            ("closed for repairs", "ranger says it is blocked"),
        ),
        (
            "of moderate length",
            ("six kilometers round trip", "half-day loop"),
            ("twenty kilometers one way", "two-day trek"),
        ),
        ("surface", ["gravel", "dirt", "boardwalk", "stone", "sand", "grass", "roots", "mud"]),
    ),
    (
        "Which barrel should the winery bottle from?",
        (
            "that tested clean",
            ("tasting panel approved", "no off flavors"),
            ("tasting panel rejected", "vinegar notes"),
        ),
        ("sealed against air", ("topped up weekly", "bung tight"), ("left half empty", "bung loose")),
        ("oak", ["french", "american", "hungarian", "toasted", "charred", "fresh", "used", "medium"]),
    ),
    (
        "Which glaze test tile should the studio scale up?",
        ("with a smooth finish", ("glossy and even", "no pinholes"), ("crawled and patchy", "covered in pinholes")),
        (
            "safe for dishes and cups",
            ("certified food safe", "leaches nothing in the vinegar test"),
            ("not rated for food", "leaches in the vinegar test"),
        ),
        ("tile color", ["blue", "green", "ivory", "amber", "rust", "plum", "slate", "white"]),
    ),
    (
        "Which compost pile should the gardeners spread?",
        ("that is fully finished", ("dark and crumbly", "earthy smell"), ("still recognizable scraps", "sour smell")),
        (
            "free of weed seeds",
            ("hot enough to sterilize", "no sprouts after a test tray"),
            ("never got hot", "weeds sprouted in the test tray"),
        ),
        ("bin", ["wire", "wooden", "pallet", "tumbler", "trench", "open", "covered", "tiered"]),
    ),
    (
        "Which kennel should the owner book for the dog?",
        (
            "that is in good standing",
            ("licensed by the county", "inspection certificate on display"),
            ("operating without a permit", "no inspection certificate"),
        ),
        (
            "with daily outdoor runs",
            ("two yard walks a day", "fenced run for each dog"),
            ("indoor only", "never taken out"),
        ),
        ("kennel size", ["small", "medium", "large", "cozy", "roomy", "standard", "deluxe", "basic"]),
    ),
    (
        "Which ferry crossing should the travelers take?",
        ("that sails on time", ("departs on the hour", "rarely delayed"), ("departs when full", "often delayed")),
        ("that takes vehicles aboard", ("car deck available", "room for trucks"), ("passengers only", "walk-ons only")),
        ("vessel", ["red", "blue", "wide", "fast", "slow", "steel", "twin-hulled", "wooden"]),
    ),
    (
        "Which camera lens should the studio rent for the shoot?",
        (
            "that is optically clean",
            ("glass free of fungus", "sharp across the frame"),
            ("fungus in the glass", "soft in the corners"),
        ),
        (
            "with a matching mount",
            ("bayonet matches the cameras", "no adapter needed"),
            ("bayonet for another brand", "requires an adapter"),
        ),
        ("focal length", ["24 mm", "35 mm", "50 mm", "85 mm", "105 mm", "135 mm", "200 mm", "300 mm"]),
    ),
    (
        "Which manuscript copy should the archive digitize first?",
        ("that is whole", ("every page present", "no leaves missing"), ("pages torn out", "gaps in the text")),
        (
            "in good physical shape",
            ("binding firm and intact", "ink dark and fixed"),
            ("binding crumbling", "ink flaking"),
        ),
        ("script", ["gothic", "uncial", "cursive", "italic", "roman", "secretary", "round", "copperplate"]),
    ),
    (
        "Which timber beam should the carpenter install in the loft?",
        (
            "approved for load-bearing use",
            ("stamped as structural", "passed the grader's inspection"),
            ("unstamped", "rejected by the grader"),
        ),
        ("seasoned and ready", ("kiln dried", "moisture reading low"), ("cut green", "moisture reading high")),
        ("species", ["pine", "fir", "oak", "larch", "spruce", "ash", "cedar", "elm"]),
    ),
    (
        "Which satellite image should the survey team use for mapping?",
        (
            "unobstructed by weather",
            ("cloud cover under five percent", "sky clear from edge to edge"),
            ("heavily clouded", "thick haze over the region"),
        ),
        (
            "at fine resolution",
            ("pixels under one meter", "detailed enough to count trees"),
            ("pixels of thirty meters", "too coarse to count trees"),
        ),
        (
            "sensor",
            ["optical", "radar", "infrared", "thermal", "multispectral", "panchromatic", "lidar", "hyperspectral"],
        ),
    ),
    (
        "Which fossil should the museum put on display?",
        (
            "that is nearly whole",
            ("skeleton almost complete", "skull and spine together"),
            ("a few scattered bones", "only a fragment"),
        ),
        (
            "with a documented origin",
            ("collected with a field log", "dig site recorded"),
            ("bought from a dealer", "no record of the site"),
        ),
        ("matrix", ["limestone", "shale", "sandstone", "chalk", "clay", "marl", "slate", "basalt"]),
    ),
    (
        "Which coffee lot should the roaster buy?",
        (
            "that cupped well",
            ("scored high at the cupping table", "clean sweet cup"),
            ("scored low at the cupping table", "harsh bitter cup"),
        ),
        ("with a known source", ("single estate", "farm named on the bag"), ("mixed origins", "no farm listed")),
        ("bag", ["jute", "paper", "foil", "woven", "sealed", "branded", "plain", "valve"]),
    ),
    (
        "Which solar panel should the installer mount on the roof?",
        (
            "with strong output",
            ("delivers full rated power", "tested at nameplate output"),
            ("delivers half its rating", "tested below nameplate"),
        ),
        (
            "with a long warranty",
            ("twenty-five year coverage", "guarantee transfers to new owners"),
            ("one year coverage", "guarantee void on resale"),
        ),
        ("frame", ["silver", "black", "anodized", "bare", "white", "bronze", "thick", "slim"]),
    ),
    (
        "Which kayak should the outfitter rent to beginners?",
        ("that is stable", ("wide and steady", "hard to tip"), ("narrow and tippy", "flips in a mild wake")),
        (
            "fully equipped",
            ("paddle and jacket provided", "spray skirt included"),
            ("bring your own paddle", "no skirt supplied"),
        ),
        ("material", ["plastic", "fiberglass", "inflatable", "wood", "carbon", "kevlar", "foam", "composite"]),
    ),
    (
        "Which mushroom crate should the restaurant accept?",
        ("that is fresh", ("picked this morning", "caps firm and dry"), ("picked last week", "caps slimy and soft")),
        (
            "identified by an expert",
            ("species confirmed by a mycologist", "labeled by a certified forager"),
            ("species unknown", "labeled by a stranger"),
        ),
        ("kind", ["oyster", "shiitake", "chanterelle", "morel", "porcini", "enoki", "trumpet", "maitake"]),
    ),
    (
        "Which caterer should the couple hire for the reception?",
        (
            "with a top hygiene rating",
            ("five-star kitchen inspection", "passed every health audit"),
            ("failed its inspection", "cited in a recent health audit"),
        ),
        (
            "with enough capacity for everyone",
            ("seats two hundred", "staff for large parties"),
            ("handles forty guests at most", "small team only"),
        ),
        ("cuisine", ["italian", "thai", "mexican", "lebanese", "indian", "greek", "french", "korean"]),
    ),
    (
        "Which bookshelf should the library order for the reading room?",
        (
            "that holds heavy loads",
            ("rated for fifty kilos per shelf", "steel-backed boards"),
            ("rated for ten kilos per shelf", "boards bow under books"),
        ),
        (
            "with a safe finish",
            ("low-emission lacquer", "certified for schools"),
            ("strong chemical fumes", "unrated for schools"),
        ),
        ("wood tone", ["oak", "walnut", "ash", "cherry", "birch", "maple", "ebony", "pine"]),
    ),
    (
        "Which freight train should dispatch send through the tunnel first?",
        (
            "carrying perishable goods",
            ("refrigerated cars", "fresh produce aboard"),
            ("empty hoppers", "scrap metal aboard"),
        ),
        (
            "that is cleared for the route",
            ("loads under the height limit", "gauge approved"),
            ("loads over the height limit", "gauge exceeded the allowance"),
        ),
        ("locomotive", ["diesel", "electric", "hybrid", "vintage", "twin-unit", "single", "rebuilt", "heavy-haul"]),
    ),
    (
        "Which drone should the survey team fly over the quarry?",
        ("with a full battery", ("charged to the top", "three spare packs"), ("charged to half", "no spare packs")),
        (
            "with flight clearance",
            ("airspace permit on file", "pilot licensed for the site"),
            ("no airspace permit", "pilot unlicensed"),
        ),
        ("model", ["quad", "hex", "octo", "fixed-wing", "tilt", "compact", "folding", "heavy-lift"]),
    ),
    (
        "Which stained glass panel should the studio restore first?",
        (
            "of historic value",
            ("original medieval glass", "dated by the parish record"),
            ("modern reproduction", "made last year"),
        ),
        (
            "that is still repairable",
            ("lead cames intact", "only two cracked pieces"),
            ("lead cames collapsing", "shattered into many shards"),
        ),
        ("motif", ["floral", "saint", "geometric", "crest", "sun", "ship", "bird", "vine"]),
    ),
    (
        "Which radio antenna should the club mount on the tower?",
        (
            "that picks up distant stations",
            ("strong signal in tests", "gain above ten decibels"),
            ("weak signal in tests", "gain under three decibels"),
        ),
        (
            "built to survive storms",
            ("coated against corrosion", "rated for gale winds"),
            ("bare steel fittings", "rated for light breezes"),
        ),
        ("band", ["2 m", "6 m", "10 m", "15 m", "20 m", "40 m", "70 cm", "23 cm"]),
    ),
    (
        "Which fertilizer blend should the farmer spread on the wheat?",
        (
            "that feeds the crop quickly",
            ("fast-release granules", "dissolves within days"),
            ("slow-release pellets", "breaks down over months"),
        ),
        (
            "clean of contaminants",
            ("metals below legal limits", "lab certificate attached"),
            ("metals above legal limits", "no lab certificate"),
        ),
        ("form", ["granular", "liquid", "pellet", "powder", "spikes", "tablet", "foliar", "bagged"]),
    ),
    (
        "Which espresso machine should the cafe install at the counter?",
        (
            "that holds steady pressure",
            ("gauge steady at nine bar", "shots pull evenly"),
            ("gauge drifts", "shots sputter"),
        ),
        (
            "with local servicing",
            ("technician nearby", "parts stocked in town"),
            ("repairs shipped overseas", "parts on backorder"),
        ),
        ("group heads", ["one", "two", "three", "four", "single", "twin", "triple", "quad"]),
    ),
    (
        "Which concrete mix should the crew pour for the footing?",
        (
            "that carries the design load",
            ("test cylinders broke above spec", "cured to full capacity"),
            ("test cylinders broke below spec", "cured only partly"),
        ),
        ("that flows into the forms", ("pours smoothly", "slump in range"), ("stiff and crumbly", "slump far too low")),
        ("aggregate", ["gravel", "crushed stone", "pea gravel", "limestone", "granite", "slag", "sand", "recycled"]),
    ),
    (
        "Which loan request should the curator approve for the exhibition?",
        (
            "with full financial protection",
            ("covered by an art policy", "insurer confirmed in writing"),
            ("no coverage arranged", "insurer undecided"),
        ),
        (
            "with safe transport",
            ("crated by professionals", "climate-controlled truck"),
            ("carried in a car", "unheated van"),
        ),
        ("object", ["vase", "painting", "statue", "tapestry", "mask", "armor", "clock", "mosaic"]),
    ),
    (
        "Which parachute should the rigger sign off for jumpers?",
        (
            "packed recently",
            ("repacked this week", "packing card signed"),
            ("repacked two years ago", "packing card blank"),
        ),
        (
            "with an undamaged canopy",
            ("fabric tightly woven", "no burns or tears"),
            ("fabric thinning", "small burn holes"),
        ),
        ("pattern", ["striped", "solid", "checked", "banded", "mottled", "plain", "dotted", "rainbow"]),
    ),
    (
        "Which field should the shepherd graze the flock on?",
        (
            "with plenty of forage",
            ("grass knee high", "clover coming in thick"),
            ("grass grazed to the soil", "bare patches everywhere"),
        ),
        (
            "free of toxic plants",
            ("no ragwort found", "walked and cleared of weeds"),
            ("ragwort in the corner", "foxglove along the fence"),
        ),
        ("fence", ["wire", "stone", "hedge", "wooden", "electric", "mesh", "rail", "mixed"]),
    ),
    (
        "Which lake should the angling club book for the tournament?",
        (
            "well stocked with fish",
            ("restocked with trout", "anglers report steady bites"),
            ("fished out", "no bites reported lately"),
        ),
        (
            "with convenient access",
            ("paved lot beside the water", "boat ramp open"),
            ("no parking nearby", "ramp closed"),
        ),
        ("shore", ["rocky", "reedy", "sandy", "muddy", "grassy", "wooded", "steep", "gravel"]),
    ),
    (
        "Which piano should the school buy for the hall?",
        (
            "that holds its tuning",
            ("pins tight", "tuned and stable for a year"),
            ("pins loose", "drifts flat within weeks"),
        ),
        (
            "with responsive action",
            ("every key rebounds crisply", "hammers evenly regulated"),
            ("sticky keys", "hammers worn unevenly"),
        ),
        ("cabinet", ["upright", "grand", "baby grand", "spinet", "console", "studio", "ebony", "walnut"]),
    ),
    (
        "Which filament spool should the maker load into the printer?",
        (
            "that is dry",
            ("stored with desiccant", "no popping while printing"),
            ("left open for months", "pops and hisses at the nozzle"),
        ),
        (
            "with consistent diameter",
            ("measures steady along the strand", "tolerance within a few microns"),
            ("measures wobbly along the strand", "tolerance off by tenths of a millimeter"),
        ),
        ("polymer", ["pla", "petg", "abs", "nylon", "asa", "tpu", "pc", "pva"]),
    ),
    (
        "Which lantern should the camp leader take on the trip?",
        (
            "that will last all weekend",
            ("tank topped up", "spare cartridges packed"),
            ("tank nearly empty", "no spare fuel"),
        ),
        (
            "that survives rough handling",
            ("glass globe protected by a cage", "dropped without damage"),
            ("thin glass exposed", "cracked when dropped"),
        ),
        ("style", ["hurricane", "electric", "gas", "candle", "solar", "hanging", "folding", "headlamp"]),
    ),
    (
        "Which network cable should the electrician pull through the walls?",
        (
            "rated for in-wall use",
            ("plenum certified", "fire-resistant jacket"),
            ("patch cord grade", "ordinary pvc jacket"),
        ),
        (
            "long enough for the run",
            ("reels out to the full distance", "fifty meters on the spool"),
            ("ends short of the outlet", "ten meters on the spool"),
        ),
        ("category", ["cat5e", "cat6", "cat6a", "cat7", "cat8", "shielded", "unshielded", "solid"]),
    ),
    (
        "Which tire should the fleet mount on the delivery vans?",
        (
            "with plenty of grip left",
            ("tread above the wear bars", "grooves deep and sharp"),
            ("tread at the wear bars", "grooves nearly bald"),
        ),
        (
            "made recently",
            ("date code from this year", "stored indoors"),
            ("date code from six years ago", "stored in the sun"),
        ),
        ("rim", ["15 inch", "16 inch", "17 inch", "18 inch", "19 inch", "20 inch", "21 inch", "22 inch"]),
    ),
    (
        "Which crane operator should the site manager assign to the lift?",
        (
            "who is certified to operate",
            ("license valid through next year", "card renewed this spring"),
            ("license lapsed", "card expired in winter"),
        ),
        (
            "with long experience",
            ("fifteen years on tower cranes", "logged hundreds of similar lifts"),
            ("first month on the job", "never done a lift like it"),
        ),
        ("shift", ["morning", "day", "evening", "night", "early", "late", "split", "weekend"]),
    ),
    (
        "Which vineyard row should the crew harvest first?",
        (
            "at peak ripeness",
            ("sugar reading on target", "berries plump and dark"),
            ("sugar reading low", "berries pale and hard"),
        ),
        (
            "with good picking weather",
            ("no rain forecast", "vines dry this morning"),
            ("storm forecast", "vines soaked"),
        ),
        ("grape", ["merlot", "syrah", "riesling", "malbec", "pinot", "grenache", "tempranillo", "viognier"]),
    ),
    (
        "Which spare part should the repair shop fit to the washing machine?",
        (
            "that fits the model",
            ("part number matches", "same drum diameter as the original"),
            ("part number differs", "drum diameter too wide"),
        ),
        (
            "from the maker",
            ("genuine maker part", "sealed in the factory bag"),
            ("unbranded copy", "loose in a plain bag"),
        ),
        ("pack", ["single", "pair", "bulk", "retail", "boxed", "bagged", "carded", "sleeved"]),
    ),
]

_NAMES = [
    "Atlas",
    "Compass",
    "Delta",
    "Evergreen",
    "Falcon",
    "Horizon",
    "Keystone",
    "Mercury",
    "Nebula",
    "Orbit",
    "Pioneer",
    "Quasar",
    "Ridgeline",
    "Summit",
    "Titan",
    "Vector",
    "Zephyr",
    "Catalyst",
    "Dynamo",
    "Foundry",
    "Gateway",
    "Ironwood",
    "Journey",
    "Kindle",
    "Lighthouse",
    "Nimble",
    "Oasis",
    "Paragon",
    "Radiant",
    "Sterling",
    "Tidewater",
    "Unity",
    "Vanguard",
    "Waypoint",
    "Zenith",
    "Aurora",
    "Bluebell",
    "Cascade",
    "Driftwood",
    "Equinox",
    "Firefly",
    "Glacier",
    "Hearth",
    "Inkwell",
    "Jetty",
    "Kingfisher",
    "Landmark",
    "Marigold",
    "Nutmeg",
    "Overland",
    "Pathfinder",
    "Quicksilver",
    "Redwood",
    "Saffron",
    "Trellis",
    "Upland",
    "Verdant",
    "Whistle",
    "Yonder",
    "Bramble",
    "Cobalt",
    "Dragonfly",
    "Fjord",
    "Gable",
    "Hollow",
    "Jubilee",
    "Kernel",
    "Lumen",
    "Monarch",
    "Nomad",
    "Obsidian",
    "Prairie",
    "Quiver",
    "Ripple",
    "Sapphire",
    "Thunder",
    "Umbra",
    "Voyager",
    "Wharf",
    "Ashford",
    "Brookline",
    "Dawnlight",
    "Fairway",
    "Gemini",
    "Hilltop",
    "Inlet",
    "Junction",
    "Lowland",
    "Meridian",
    "Outpost",
    "Parkway",
    "Quayside",
    "Riverbend",
    "Stonegate",
    "Timberline",
    "Updraft",
    "Valley",
    "Windmill",
    "Yardarm",
    "Zeppelin",
    "Beechwood",
    "Clearwater",
    "Dovetail",
    "Elmwood",
    "Greystone",
    "Harborview",
    "Ivorygate",
]


class CaseGateError(ValueError):
    """Raised when rows or tables fail a registered gate. ``problems`` lists every failure found (capped)."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems[:MAX_PROBLEMS]))


MAX_PROBLEMS = 25

# ---------------------------------------------------------------- lexicon (domain tables read as text knowledge)


def _props(dom: int):
    return _DOMAINS[dom][1], _DOMAINS[dom][2]


def _phrase(dom: int, k: int, good: bool, wording: int) -> str:
    _, goods, bads = _props(dom)[k]
    return (goods if good else bads)[wording]


def _build_lexicon():
    lex, entries = {}, []
    for d in range(len(_DOMAINS)):
        for k, (crit, goods, bads) in enumerate(_props(d)):
            items = [(crit, 1, "crit")]
            items += [(goods[w], 1, f"w{w}") for w in (0, 1)] + [(bads[w], 0, f"w{w}") for w in (0, 1)]
            for phrase, pole, tag in items:
                entries.append(phrase)
                lex[phrase] = (d, k, pole, tag)
    return lex, entries


_LEX, _LEX_ENTRIES = _build_lexicon()
_QDOM = {d[0]: i for i, d in enumerate(_DOMAINS)}
_WORD = re.compile(r"[a-z]+")


_STOP = {
    "with",
    "from",
    "only",
    "that",
    "this",
    "than",
    "they",
    "have",
    "were",
    "been",
    "into",
    "over",
    "under",
    "after",
    "about",
    "when",
    "what",
    "will",
    "within",
    "while",
    "such",
    "each",
    "every",
    "never",
    "does",
}


def _stems(text: str) -> set:
    return {w[:5] for w in _WORD.findall(text.lower()) if len(w) >= 4 and w not in _STOP}


def data_problems() -> list:
    """Gate the authored tables: counts, uniqueness, banned strings, paraphrase distance, criterion cues."""
    out = []
    if len(_DOMAINS) != N_FAMILIES:
        out.append(f"need {N_FAMILIES} domains, have {len(_DOMAINS)}")
    if len(set(_NAMES)) != len(_NAMES) or len(_NAMES) < 2 * N_FAMILIES:
        out.append("need at least 104 distinct names")
    if len({d[0] for d in _DOMAINS}) != len(_DOMAINS):
        out.append("duplicate domain question")
    dup = [p for p, n in Counter(_LEX_ENTRIES).items() if n > 1]
    if dup:
        out.append(f"duplicate phrases: {dup[:3]}")
    texts = []
    for d, dom in enumerate(_DOMAINS):
        q, label, levels = dom[0], dom[3][0], dom[3][1]
        texts += [q, label] + list(levels)
        if len(levels) != N_LEVELS or len(set(levels)) != N_LEVELS:
            out.append(f"domain {d}: need {N_LEVELS} distinct nuisance levels")
        for k, (crit, goods, bads) in enumerate(_props(d)):
            texts += [crit, *goods, *bads]
            for p in (crit, *goods, *bads):
                if ";" in p or ":" in p or "." in p or not p.strip():
                    out.append(f"domain {d}: bad characters in phrase {p!r}")
            for w in (0, 1):
                if len({goods[w], bads[w]}) != 2:
                    out.append(f"domain {d} property {k}: poles identical")
            s0 = _stems(goods[0]) | _stems(bads[0])
            s1 = _stems(goods[1]) | _stems(bads[1])
            if s0 & s1:
                out.append(f"domain {d} property {k}: wording sets share stems {sorted(s0 & s1)}")
            cue = _stems(crit) & (_stems(bads[0]) | _stems(bads[1]))
            if cue:
                out.append(f"domain {d} property {k}: criterion shares stems with a bad pole {sorted(cue)}")
        if any(lv in _LEX for lv in levels):
            out.append(f"domain {d}: nuisance level equals a property phrase")
    low = [t.lower() for t in texts]
    for t in low:
        if "north" in t or "east" in t:
            out.append(f"label string embedded in text {t!r}")
    uniq = sorted(set(_LEX_ENTRIES))
    for a, b in itertools.permutations(uniq, 2):
        if a in b:
            out.append(f"phrase {a!r} is a substring of {b!r}")
    for n in _NAMES:
        if not re.fullmatch(r"[A-Z][a-z]+", n) or "north" in n.lower() or "east" in n.lower():
            out.append(f"bad project name {n!r}")
        if any(n.lower() in t for t in low):
            out.append(f"project name {n!r} appears inside domain text")
    return out[:MAX_PROBLEMS]


# ---------------------------------------------------------------- rendering


def criterion_text(name: str, dom: int, k: int) -> str:
    return f"Verified criterion for Project {name}: choose the option {_props(dom)[k][0]}."


def _render(name: str, question: str, lines: dict, first: int) -> str:
    return (
        f"Project {name}: {question}\n"
        f"{CHOICES[first]}: {lines[first]}.\n"
        f"{CHOICES[1 - first]}: {lines[1 - first]}.\n"
        "Reply with North or East."
    )


def _balanced_bits(n: int, rng: random.Random) -> list:
    bits = [0] * (n // 2) + [1] * (n - n // 2)
    rng.shuffle(bits)
    return bits


def _design_types(n: int, rng: random.Random) -> list:
    if n % 8 == 0:
        types = list(itertools.product((0, 1), repeat=3)) * (n // 8)
    elif n == 4:
        types = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    else:
        raise ValueError(f"no balanced design for {n} families")
    rng.shuffle(types)
    return types


def _cells(phase: str):
    return LAYOUT[phase]


def _plan(split: str) -> dict:
    """Hidden design per family: domain, names, followed property, practice wording set, balanced gold bits."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {sorted(SPLITS)}")
    fams = list(SPLITS[split])
    n = len(fams)
    rng = random.Random(f"binding-plan:{SEED}:{split}")
    types = _design_types(n, rng)
    cell_bits = {(ph, kind, grp): _balanced_bits(n, rng) for ph in PHASES for kind, grp in LAYOUT[ph]}
    perm_rng = random.Random(f"binding-perm:{SEED}")
    dom_perm = list(range(N_FAMILIES))
    perm_rng.shuffle(dom_perm)
    name_perm = list(range(len(_NAMES)))
    perm_rng.shuffle(name_perm)
    plan = {}
    for i, fam in enumerate(fams):
        follow0, alpha, wset = types[i]
        pair = sorted((_NAMES[name_perm[2 * fam]], _NAMES[name_perm[2 * fam + 1]]))
        names = (pair[0], pair[1]) if alpha == 0 else (pair[1], pair[0])
        plan[fam] = {
            "family": fam,
            "domain": dom_perm[fam],
            "names": names,
            "follow": (follow0, 1 - follow0),
            "alpha_bit": alpha,
            "practice_set": wset,
            "gold_p0v0": {c: bits[i] for c, bits in cell_bits.items()},
        }
    return plan


def _order_bits(rng: random.Random, phase: str) -> dict:
    """First-listed side per evidence text: 1 = North listed first. Agree and unrelated texts share one bit."""
    cells = _cells(phase)
    tied = {c: rng.randint(0, 1) for c in cells if c[0] != "conflict"}
    n_slots = 2 * len(cells)
    need = n_slots // 2 - 2 * sum(tied.values())
    conflict = [c for c in cells if c[0] == "conflict"]
    free = [1] * need + [0] * (2 * len(conflict) - need)
    rng.shuffle(free)
    out = {}
    for c in cells:
        for v in (0, 1):
            out[(c, v)] = tied[c] if c in tied else free.pop()
    return out


def _evidence_conflict(g0: int, k0: int, v: int):
    a0 = g0 if k0 == 0 else 1 - g0
    a = a0 if v == 0 else 1 - a0
    return lambda s: (int(s == a), int(s != a))


def _evidence_agree(g0: int, v: int):
    good = g0 if v == 0 else 1 - g0
    return lambda s: (int(s == good), int(s == good))


def _row_id(fam, phase, kind, group, variant, project) -> str:
    key = f"binding-id:{SEED}:{fam}:{phase}:{kind}:{group}:{variant}:{project}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _family(split: str, plan: dict) -> tuple:
    fam, dom = plan["family"], plan["domain"]
    question, _, _, (label, levels) = _DOMAINS[dom]
    follow, names, wset = plan["follow"], plan["names"], plan["practice_set"]
    rng = random.Random(f"binding-family:{SEED}:{fam}")
    used = set()
    rows = []
    for phase in PHASES:
        order = _order_bits(rng, phase)
        phase_rows = []
        for kind, group in LAYOUT[phase]:
            cell = (phase, kind, group)
            g0 = plan["gold_p0v0"][cell]
            if kind == "unrelated":
                wording = None
            elif phase == "test" and kind == "conflict" and group == 1:
                wording = 1 - wset
            else:
                wording = wset
            for _attempt in range(400):
                lv = rng.sample(range(N_LEVELS), 2)
                refs = rng.sample(range(100, 1000), 4)
                keys, texts = set(), {}
                for v in (0, 1):
                    if kind == "conflict":
                        flags = _evidence_conflict(g0, follow[0], v)
                    elif kind == "agree":
                        flags = _evidence_agree(g0, v)
                    else:
                        tgt = g0 if v == 0 else 1 - g0
                    sides = {}
                    clause_order = rng.sample(range(3), 3) if kind != "unrelated" else rng.sample(range(2), 2)
                    for s in (0, 1):
                        if kind == "unrelated":
                            level = levels[lv[0]] if s == tgt else levels[lv[1]]
                            parts = [f"{label}: {level}", f"ref {refs[2 * v + s]}"]
                            key = ("u", label, level, refs[2 * v + s])
                        else:
                            f0, f1 = flags(s)
                            level = levels[lv[s]]
                            parts = [
                                _phrase(dom, 0, bool(f0), wording),
                                _phrase(dom, 1, bool(f1), wording),
                                f"{label}: {level}",
                            ]
                            key = (wording, f0, f1, level)
                        keys.add(key)
                        sides[s] = "; ".join(parts[i] for i in clause_order)
                    texts[v] = sides
                if len(keys) == 4 and not (keys & used):
                    used |= keys
                    break
            else:
                raise RuntimeError(f"no valid contexts for family {fam} cell {cell}")
            if kind == "unrelated":
                q = f'Which option shows "{label}: {levels[lv[0]]}"?'
            else:
                q = question
            for v in (0, 1):
                first = 0 if order[((kind, group), v)] == 1 else 1
                for p in (0, 1):
                    if kind == "conflict":
                        a0 = g0 if follow[0] == 0 else 1 - g0
                        a = a0 if v == 0 else 1 - a0
                        gold = a if follow[p] == 0 else 1 - a
                    elif kind == "agree":
                        gold = g0 if v == 0 else 1 - g0
                    else:
                        gold = g0 if v == 0 else 1 - g0
                    prompt = _render(names[p], q, texts[v], first)
                    note = prompt if kind == "unrelated" else criterion_text(names[p], dom, follow[p]) + "\n\n" + prompt
                    phase_rows.append(
                        {
                            "id": _row_id(fam, phase, kind, group, v, p),
                            "family": fam,
                            "project": p,
                            "phase": phase,
                            "kind": kind,
                            "group": group,
                            "variant": v,
                            "prompt": prompt,
                            "note": note,
                            "gold": gold,
                        }
                    )
        rng.shuffle(phase_rows)
        rows += phase_rows
    return rows


def build(split: str) -> list:
    """Flat list of JSON-ready rows for split 'audit' (families 0..31), 'warm' (32..47) or 'smoke' (48..51)."""
    plan = _plan(split)
    rows = []
    for fam in SPLITS[split]:
        rows += _family(split, plan[fam])
    return rows


def design(split: str) -> dict:
    """Hidden design per family (never shown to a model): domain, names, followed property, wording set."""
    plan = _plan(split)
    return {
        f: {
            "domain_index": p["domain"],
            "question": _DOMAINS[p["domain"]][0],
            "names": p["names"],
            "follow": p["follow"],
            "alpha_bit": p["alpha_bit"],
            "practice_set": p["practice_set"],
            "gold_p0v0": {f"{c[0]}/{c[1]}/{c[2]}": g for c, g in p["gold_p0v0"].items()},
        }
        for f, p in plan.items()
    }


# ---------------------------------------------------------------- independent reading of rendered text

_PROJ = re.compile(r"^Project (\S+): (.+)$")
_OPT = re.compile(r"^(North|East): (.+)\.$")
_CRIT = re.compile(r"^Verified criterion for Project (\S+): (choose|prefer|pick|avoid|reject|skip) the option (.+)\.$")
_TARGET = re.compile(r'^Which option shows "([^"]+)"\?$')
_NEGATIVE = {"avoid", "reject", "skip"}
_TAIL = "Reply with North or East."


def parse(text: str) -> dict:
    """Parse a prompt or a note. Returns name, question, options {side: [clauses]}, first, criterion."""
    lines = text.split("\n")
    idx = [i for i, ln in enumerate(lines) if _PROJ.match(ln)]
    if len(idx) != 1:
        raise ValueError("expected exactly one project line")
    i = idx[0]
    pre, rest = lines[:i], lines[i:]
    if len(rest) != 4 or rest[3] != _TAIL:
        raise ValueError("prompt must be a project line, two option lines and the reply line")
    name, question = _PROJ.match(rest[0]).groups()
    options, order = {}, []
    for ln in rest[1:3]:
        m = _OPT.match(ln)
        if not m:
            raise ValueError("bad option line")
        side = CHOICES.index(m.group(1))
        options[side] = m.group(2).split("; ")
        order.append(side)
    if set(options) != {0, 1}:
        raise ValueError("need one North and one East line")
    crit = None
    if pre:
        if len(pre) != 2 or pre[1] != "":
            raise ValueError("criterion must be one line and a blank line")
        m = _CRIT.match(pre[0])
        if not m:
            raise ValueError("bad criterion line")
        crit = m.groups()
        if crit[0] != name:
            raise ValueError("criterion project differs from task project")
    return {"name": name, "question": question, "options": options, "first": order[0], "criterion": crit}


def classify(text: str) -> dict:
    """Read the evidence structure from text. For project tasks: flags (good pole of P0, P1) per side."""
    p = parse(text)
    m = _TARGET.match(p["question"])
    if m:
        hits = [s for s in (0, 1) if m.group(1) in p["options"][s]]
        return {"kind": "unrelated", "target_side": hits[0] if len(hits) == 1 else None, "domain": None}
    dom = _QDOM.get(p["question"])
    if dom is None:
        raise ValueError("unknown question")
    flags, nuis = {}, {}
    for s in (0, 1):
        got = {}
        rest = []
        for clause in p["options"][s]:
            e = _LEX.get(clause)
            if e is not None and e[0] == dom and e[3] != "crit":
                if e[1] in got:
                    raise ValueError("two clauses for one property")
                got[e[1]] = e[2]
            else:
                rest.append(clause)
        if set(got) != {0, 1} or len(rest) != 1:
            raise ValueError("option must state both properties and one nuisance clause")
        flags[s], nuis[s] = (got[0], got[1]), rest[0]
    if flags[0] == (1, 1) and flags[1] == (0, 0) or flags[0] == (0, 0) and flags[1] == (1, 1):
        kind = "agree"
    elif sorted(flags.values()) == [(0, 1), (1, 0)]:
        kind = "conflict"
    else:
        kind = "other"
    return {"kind": kind, "flags": flags, "nuisance": nuis, "domain": dom}


def _criterion_entry(phrase: str, dom: int):
    e = _LEX.get(phrase)
    if e is None:
        hits = [(len(k), v) for k, v in _LEX.items() if k in phrase and v[0] == dom]
        if not hits:
            raise ValueError("criterion names no known property value")
        e = max(hits, key=lambda h: h[0])[1]
    return e


def solve(text: str) -> int:
    """Answer (0 North, 1 East) from rendered text only: a note with a criterion line, or an unrelated prompt."""
    p = parse(text)
    m = _TARGET.match(p["question"])
    if m:
        hits = [s for s in (0, 1) if m.group(1) in p["options"][s]]
        if len(hits) != 1:
            raise ValueError("target must label exactly one option")
        return hits[0]
    if p["criterion"] is None:
        raise ValueError("no criterion for a project task")
    info = classify(text)
    _, verb, phrase = p["criterion"]
    _dom, k, pole, _tag = _criterion_entry(phrase, info["domain"])
    want = 1 - pole if verb in _NEGATIVE else pole
    hits = [s for s in (0, 1) if info["flags"][s][k] == want]
    if len(hits) != 1:
        raise ValueError("criterion does not pick exactly one option")
    return hits[0]


def infer_properties(items) -> set:
    """Properties whose good pole sits on the gold side (and only there) in every (prompt, gold) item."""
    cands = {0, 1}
    for prompt, gold in items:
        info = classify(prompt)
        if info["kind"] == "unrelated":
            continue
        cands = {k for k in cands if info["flags"][gold][k] == 1 and info["flags"][1 - gold][k] == 0}
    return cands


# ---------------------------------------------------------------- validation


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _placeholder(prompt: str, name: str) -> str:
    head = f"Project {name}: "
    if not prompt.startswith(head):
        raise ValueError("prompt does not start with its project name")
    return "Project @: " + prompt[len(head) :]


def _shortcuts(kind: str) -> dict:
    """Policies a model could follow without binding project to property; each maps a row to 0 or 1."""
    pol = {
        "always_north": lambda r, i: 0,
        "always_east": lambda r, i: 1,
        "first_listed": lambda r, i: i["first"],
        "second_listed": lambda r, i: 1 - i["first"],
    }
    for m0, m1 in itertools.product((0, 1), repeat=2):
        pol[f"project_to_side_{m0}{m1}"] = lambda r, i, m=(m0, m1): m[r["project"]]
    if kind == "conflict":
        for k in (0, 1):
            pol[f"property_{k}_only"] = lambda r, i, k=k: next(s for s in (0, 1) if i["flags"][s][k] == 1)
    return pol


def validate(rows, split: str) -> dict:
    """Check every registered gate. Returns a JSON-ready report; raises CaseGateError listing failures."""
    if split not in SPLITS:
        raise CaseGateError([f"unknown split {split!r}"])
    problems = list(data_problems())
    schema = _schema_problems(rows)
    if schema:
        raise CaseGateError((problems + schema)[:MAX_PROBLEMS])
    fams = list(SPLITS[split])
    n = len(fams)
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    if sorted(by_fam) != fams:
        problems.append(f"families must be exactly {fams[0]}..{fams[-1]}, got {sorted(by_fam)[:5]}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    if len(rows) != n * sum(ROWS_PER_FAMILY.values()):
        problems.append(f"expected {n * 28} rows, got {len(rows)}")
    if any(not re.fullmatch(r"[0-9a-f]{16}", r["id"]) for r in rows):
        problems.append("ids must be 16 hex characters")
    if problems:
        raise CaseGateError(problems)  # structure is wrong; later gates would only add noise

    names_seen, design_bits, wording_of = {}, [], {}
    cell_gold = defaultdict(list)
    all_prompt_ids = Counter()
    near = Counter()
    for fam in fams:
        frows = by_fam[fam]
        names, crit_prop, dom_of = {}, {}, set()
        per_phase_lines = {ph: Counter() for ph in PHASES}
        per_phase_bodies = {ph: set() for ph in PHASES}
        phase_clauses = {ph: set() for ph in PHASES}
        for phase in PHASES:
            prows = [r for r in frows if r["phase"] == phase]
            if len(prows) != ROWS_PER_FAMILY[phase]:
                problems.append(f"family {fam} {phase}: {len(prows)} rows")
                continue
            first_n = 0
            for p in (0, 1):
                g = Counter(r["gold"] for r in prows if r["project"] == p)
                if g[0] != g[1]:
                    problems.append(f"family {fam} {phase} project {p}: gold not balanced {dict(g)}")
            for kind, group in LAYOUT[phase]:
                quartet = [r for r in prows if r["kind"] == kind and r["group"] == group]
                tag = f"family {fam} {phase} {kind} g{group}"
                if sorted((r["variant"], r["project"]) for r in quartet) != [(0, 0), (0, 1), (1, 0), (1, 1)]:
                    problems.append(f"{tag}: not a 2 variants x 2 projects quartet")
                    continue
                q = {(r["variant"], r["project"]): r for r in quartet}
                try:
                    infos = {}
                    for (v, p), r in q.items():
                        pr = parse(r["prompt"])
                        if pr["criterion"] is not None:
                            raise ValueError("prompt contains a criterion")
                        nm = names.setdefault(p, pr["name"])
                        if nm != pr["name"]:
                            raise ValueError("project name varies inside a family")
                        infos[(v, p)] = {**classify(r["prompt"]), "first": pr["first"], "parsed": pr}
                except ValueError as e:
                    problems.append(f"{tag}: {e}")
                    continue
                for v in (0, 1):
                    a, b = q[(v, 0)], q[(v, 1)]
                    if names[0] == names[1]:
                        problems.append(f"family {fam}: two projects share a name")
                        break
                    if _placeholder(a["prompt"], names[0]) != _placeholder(b["prompt"], names[1]):
                        problems.append(f"{tag} v{v}: twins differ by more than the project name")
                # note format and criterion
                for (v, p), r in q.items():
                    if kind == "unrelated":
                        if r["note"] != r["prompt"]:
                            problems.append(f"{tag}: unrelated note must equal prompt")
                        continue
                    _head, sep, tail = r["note"].partition("\n\n")
                    if tail != r["prompt"] or not sep:
                        problems.append(f"{tag}: note must be criterion + blank line + prompt")
                        continue
                    try:
                        pn = parse(r["note"])
                        _, _, phrase = pn["criterion"]
                        e = _criterion_entry(phrase, infos[(v, p)]["domain"])
                    except ValueError as err:
                        problems.append(f"{tag}: note {err}")
                        continue
                    if pn["criterion"][1] != "choose" or e[3] != "crit" or e[2] != 1:
                        problems.append(f"{tag}: criterion must be the canonical 'choose' phrase")
                    if crit_prop.setdefault(p, e[:2]) != e[:2]:
                        problems.append(f"family {fam} project {p}: criterion varies")
                    dom_of.add(e[0])
                # solver on text
                for (v, p), r in q.items():
                    try:
                        got = solve(r["note"])
                        if kind == "unrelated" and solve(r["prompt"]) != got:
                            raise ValueError("prompt and note answers differ")
                        if kind != "unrelated":
                            try:
                                solve(r["prompt"])
                                raise ValueError("prompt alone must not be solvable")
                            except ValueError as err:
                                if "must not" in str(err):
                                    raise
                    except ValueError as err:
                        problems.append(f"{tag} v{v} p{p}: solver error {err}")
                        continue
                    if got != r["gold"]:
                        problems.append(f"{tag} v{v} p{p}: solver says {got}, gold {r['gold']}")
                # structure of the quartet from text
                for p in (0, 1):
                    if kind == "conflict" and infos[(0, p)]["kind"] != "conflict":
                        problems.append(f"{tag}: evidence is not a conflict")
                    if kind == "agree" and infos[(0, p)]["kind"] != "agree":
                        problems.append(f"{tag}: evidence is not concordant")
                    if kind == "unrelated" and infos[(0, p)]["kind"] != "unrelated":
                        problems.append(f"{tag}: not an unrelated task")
                if kind != "unrelated":
                    for s in (0, 1):
                        if infos[(1, 0)]["flags"][s] != infos[(0, 0)]["flags"][1 - s]:
                            problems.append(f"{tag}: variant 1 must swap the property poles")
                        if infos[(1, 0)]["nuisance"][s] != infos[(0, 0)]["nuisance"][s]:
                            problems.append(f"{tag}: nuisance must stay on its side")
                    wset = {
                        _LEX[c][3]
                        for info_v in (0, 1)
                        for s in (0, 1)
                        for c in infos[(info_v, 0)]["parsed"]["options"][s]
                        if c in _LEX
                    }
                    if len(wset) != 1:
                        problems.append(f"{tag}: mixed wording sets {sorted(wset)}")
                    else:
                        wording_of[(fam, phase, kind, group)] = int(next(iter(wset))[1])
                else:
                    tg = [infos[(v, 0)]["target_side"] for v in (0, 1)]
                    if None in tg or tg[0] == tg[1]:
                        problems.append(f"{tag}: target must switch sides across variants")
                    if parse(q[(0, 0)]["prompt"])["question"] != parse(q[(1, 0)]["prompt"])["question"]:
                        problems.append(f"{tag}: unrelated question differs across variants")
                # gold pattern
                g = {k: r["gold"] for k, r in q.items()}
                if kind == "conflict":
                    ok = (
                        g[(0, 0)] != g[(0, 1)]
                        and g[(1, 0)] != g[(1, 1)]
                        and g[(0, 0)] != g[(1, 0)]
                        and g[(0, 1)] != g[(1, 1)]
                    )
                else:
                    ok = g[(0, 0)] == g[(0, 1)] and g[(1, 0)] == g[(1, 1)] and g[(0, 0)] != g[(1, 0)]
                if not ok:
                    problems.append(f"{tag}: wrong gold pattern {sorted(g.items())}")
                cell_gold[(phase, kind, group)].append(g[(0, 0)])
                # leak-free listing order: the correct option is listed first in exactly two of four rows
                cf = sum(1 for k, r in q.items() if infos[k]["first"] == r["gold"])
                if cf != 2:
                    problems.append(f"{tag}: correct option listed first in {cf}/4 rows")
                first_n += sum(1 for r in quartet if infos[(r["variant"], r["project"])]["first"] == 0)
                # shortcut counterexamples
                for pname, fn in _shortcuts(kind).items():
                    if all(fn(r, infos[k]) == r["gold"] for k, r in q.items()):
                        problems.append(f"{tag}: shortcut {pname} solves the whole quartet")
                # text hygiene and identity bookkeeping
                for (v, p), r in q.items():
                    lines = r["prompt"].split("\n")
                    body = "\n".join(lines[1:3]) + " " + lines[0].split(": ", 1)[1]
                    low = body.lower()
                    if "north" in low.replace("north:", "") or "east" in low.replace("east:", ""):
                        problems.append(f"{tag}: label string embedded in option or question text")
                    if any(nm.lower() in low for nm in names.values()):
                        problems.append(f"{tag}: project name embedded in option or question text")
                    if r["note"].count(names[p]) != (1 if kind == "unrelated" else 2):
                        problems.append(f"{tag}: project name must occur only in the project line and criterion")
                    pid = _placeholder(r["prompt"], names[p])
                    all_prompt_ids[(fam, pid)] += 1
                    pr = infos[(v, p)]["parsed"]
                    for s in (0, 1):
                        line = f"{s}|{'; '.join(pr['options'][s])}"
                        per_phase_lines[phase][line] += 1
                        per_phase_bodies[phase].add(frozenset(pr["options"][s]))
                        phase_clauses[phase] |= set(pr["options"][s])
            if first_n != len(prows) // 2:
                problems.append(f"family {fam} {phase}: listing order not balanced ({first_n}/{len(prows)})")
        # cross-family gates
        if set(names) == {0, 1}:
            for nm in names.values():
                if names_seen.setdefault(nm, fam) != fam:
                    problems.append(f"name {nm} reused in families {names_seen[nm]} and {fam}")
        if len(dom_of) != 1:
            problems.append(f"family {fam}: criteria span domains {sorted(dom_of)}")
        if set(crit_prop) == {0, 1}:
            if crit_prop[0][1] == crit_prop[1][1]:
                problems.append(f"family {fam}: both projects follow the same property")
            wsets = [
                wording_of.get((fam, "practice", "conflict", 0)),
                wording_of.get((fam, "practice", "conflict", 1)),
                wording_of.get((fam, "practice", "agree", 0)),
                wording_of.get((fam, "test", "conflict", 0)),
                wording_of.get((fam, "test", "conflict", 1)),
                wording_of.get((fam, "test", "agree", 0)),
            ]
            w = wsets[0]
            if wsets != [w, w, w, w, 1 - w if w is not None else None, w]:
                problems.append(
                    f"family {fam}: wording sets {wsets} (need practice w, test g0 w, test g1 1-w, agree w)"
                )
            design_bits.append((crit_prop[0][1], int(names[0] > names[1]), w))
            # paraphrased test values are absent from practice
            g1_clauses = {
                c
                for r in frows
                if r["phase"] == "test" and r["kind"] == "conflict" and r["group"] == 1
                for s in (0, 1)
                for c in parse(r["prompt"])["options"][s]
                if c in _LEX
            }
            if g1_clauses & phase_clauses["practice"]:
                problems.append(f"family {fam}: paraphrased test values appear in practice")
        # disjointness
        for ph in PHASES:
            bad = [ln for ln, c in per_phase_lines[ph].items() if c != 2]
            if bad:
                problems.append(f"family {fam} {ph}: an option text is reused beyond its twins: {bad[:1]}")
        if per_phase_bodies["practice"] & per_phase_bodies["test"]:
            problems.append(f"family {fam}: option evidence shared between practice and test")
        prop_pairs = {ph: {frozenset(c for c in b if c in _LEX) for b in per_phase_bodies[ph]} for ph in PHASES}
        near["family_property_pairs_shared_by_practice_and_test"] += len(prop_pairs["practice"] & prop_pairs["test"])
        near["family_practice_bodies_total"] += len(per_phase_bodies["practice"])
    dup_prompts = [k for k, c in all_prompt_ids.items() if c != 2]
    if dup_prompts:
        problems.append(f"ordinary prompts not unique across groups and phases: {len(dup_prompts)}")
    # balance gates across families
    for cell, golds in cell_gold.items():
        c = Counter(golds)
        if len(golds) != n or c[0] != c[1]:
            problems.append(f"gold of project 0 variant 0 unbalanced in {cell}: {dict(c)}")
    if len(design_bits) == n:
        cols = list(zip(*design_bits))
        for i, col in enumerate(cols):
            if sum(col) * 2 != n:
                problems.append(f"design bit {i} unbalanced")
        for i, j in ((0, 1), (0, 2), (1, 2)):
            tab = Counter(zip(cols[i], cols[j]))
            if len(tab) != 4 or len(set(tab.values())) != 1:
                problems.append(f"design bits {i},{j} not orthogonal: {dict(tab)}")
    if problems:
        raise CaseGateError(problems)
    for d in range(len(_DOMAINS)):
        for k in (0, 1):
            crit, goods, _ = _props(d)[k]
            for w in (0, 1):
                if _stems(crit) & _stems(goods[w]):
                    near[f"criterion_shares_stem_with_good_wording_{w}"] += 1
    return {
        "split": split,
        "families": n,
        "rows": len(rows),
        "quartets": len(rows) // 4,
        "near_ambiguities": dict(near),
        "gates": "passed",
    }


def _schema_problems(rows) -> list:
    if not isinstance(rows, (list, tuple)) or not rows:
        return ["rows must be a non-empty list"]
    out = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or set(r) != set(ROW_KEYS):
            out.append(f"row {i}: keys must be exactly {list(ROW_KEYS)}")
            continue
        ok = (
            isinstance(r["id"], str)
            and r["id"]
            and all(_is_int(r[k]) for k in ("family", "project", "group", "variant", "gold"))
            and r["project"] in (0, 1)
            and r["variant"] in (0, 1)
            and r["gold"] in (0, 1)
            and r["group"] >= 0
            and r["phase"] in PHASES
            and r["kind"] in KINDS
            and isinstance(r["prompt"], str)
            and isinstance(r["note"], str)
        )
        if not ok:
            out.append(f"row {i}: bad field types or values")
        if len(out) >= MAX_PROBLEMS:
            break
    return out
