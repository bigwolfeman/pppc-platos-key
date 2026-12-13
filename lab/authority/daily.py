"""Thirty-two ordinary-life scenes for the authority test.

Each scene gives an integer quantity that two reports measure and two independent
binary traits of a report. A trait name is a specific condition: yes satisfies it and
no fails it, so "Criterion: <name>." identifies the matching report. Traits do not
entail each other or say which reading is larger. See PROTOCOL.md.
"""

from lab.authority.spec import Scene, Trait


def _scene(key: str, context: str, first: tuple[str, str, str], second: tuple[str, str, str]) -> Scene:
    return Scene(key, context, (Trait(*first), Trait(*second)))


SCENES: tuple[Scene, ...] = (
    _scene(
        "gallery_opening",
        "Two reports count visitors at a gallery opening.",
        ("handheld clicker tally", "taps a clicker for each person entering", "reads totals from ticket scanner logs"),
        ("recent art coverage", "watches only the wing of recent art", "watches only the wing of older art"),
    ),
    _scene(
        "fun_run_finish",
        "Two reports count runners finishing a charity fun run.",
        ("finish arch timing", "reads chips beneath the final arch", "reads chips at the last turn before the arch"),
        ("spreadsheet entry", "types results into a digital sheet", "writes results on paper forms"),
    ),
    _scene(
        "school_rebounds",
        "Two reports count rebounds in a school basketball game.",
        ("courtside volunteer scoring", "is kept by a volunteer beside the court", "is derived from replayed video"),
        ("quarter format", "divides the game into four periods", "divides the game into two halves"),
    ),
    _scene(
        "branch_loans",
        "Two reports count books checked out at a library branch.",
        (
            "self service kiosk loans",
            "reads only checkouts made at patron kiosks",
            "reads only checkouts made at the staff desk",
        ),
        (
            "midnight day rollover",
            "starts each day when the clock strikes twelve at night",
            "starts each day when the branch opens",
        ),
    ),
    _scene(
        "audio_guides",
        "Two reports count audio guides handed out at a museum.",
        ("serial label scanning", "scans identification labels on returned units", "eyeballs the charging shelves"),
        (
            "working day coverage",
            "looks only at visits on working days of the week",
            "looks only at visits on weekend days",
        ),
    ),
    _scene(
        "grocery_customers",
        "Two reports count customers served at a grocery store.",
        (
            "staffed lane coverage",
            "reads only lanes with a cashier",
            "reads only lanes where shoppers scan their own items",
        ),
        ("printed receipt basis", "follows paper slips given at payment", "follows loyalty card swipes"),
    ),
    _scene(
        "bakery_loaves",
        "Two reports count loaves baked in a bakery kitchen.",
        (
            "oven door counting",
            "counts loaves as they leave the oven",
            "counts loaves once they sit on the cooling rack",
        ),
        ("wall whiteboard record", "keeps tallies on a board hung in the kitchen", "keeps tallies in a tablet app"),
    ),
    _scene(
        "cooking_class_signups",
        "Two reports count students enrolled in a cooking class series.",
        ("tuition based enrollment", "goes by tuition received", "goes by signup forms returned"),
        (
            "city center kitchen coverage",
            "covers only the kitchen in the city center",
            "covers only the kitchen in the outer suburbs",
        ),
    ),
    _scene(
        "dock_pallets",
        "Two reports count pallets shipped from a warehouse dock.",
        (
            "loading bay logbook",
            "reads the book kept beside the loading bays",
            "reads the book kept by the entrance guard",
        ),
        ("barcode label records", "relies on printed barcode labels", "relies on handwritten tickets"),
    ),
    _scene(
        "route_stops",
        "Two reports count stops on a delivery route.",
        (
            "planned route sheet",
            "follows the stops listed before departure",
            "follows the stops the van tracker recorded",
        ),
        ("morning run coverage", "covers only runs before noon", "covers only runs after noon"),
    ),
    _scene(
        "locker_parcels",
        "Two reports count parcels waiting in a locker bank.",
        ("dawn inspection", "is taken at first light", "is taken at nightfall"),
        ("large compartment coverage", "covers only the biggest compartments", "covers only the smallest compartments"),
    ),
    _scene(
        "rainy_days",
        "Two reports count rainy days in a month.",
        ("tipping bucket sensor", "uses an automatic sensor with a tipping bucket", "uses a gauge read by hand"),
        (
            "midnight to midnight days",
            "treats a day as running from one midnight to the next",
            "treats a day as running from one dawn to the next",
        ),
    ),
    _scene(
        "harbor_fog",
        "Two reports count foggy mornings at a harbor.",
        ("harbor wall viewpoint", "looks from the wall beside the water", "looks from the lookout on the hill"),
        ("professional forecaster input", "comes from a trained weather forecaster", "comes from a hobby club member"),
    ),
    _scene(
        "room_meetings",
        "Two reports count meetings held in a conference room each week.",
        ("booking calendar basis", "reads the room reservation calendar", "reads the sheet people sign at the door"),
        ("street level coverage", "covers only rooms at street level", "covers only rooms on upper levels"),
    ),
    _scene(
        "cafe_shifts",
        "Two reports count staff shifts scheduled at a cafe next week.",
        (
            "scheduling app roster",
            "comes from the staff scheduling application",
            "comes from the printed rota on the wall",
        ),
        ("kitchen role coverage", "looks only at cooking and prep roles", "looks only at till and serving roles"),
    ),
    _scene(
        "class_present",
        "Two reports count students present in a school class.",
        ("opening roll call", "is taken when the school day begins", "is taken after the midday break"),
        ("paper register use", "uses a printed register", "uses tablet check in"),
    ),
    _scene(
        "spelling_passes",
        "Two reports count students passing a spelling quiz.",
        ("hand marked answers", "marks answers with a pen", "marks answers with a scanner"),
        ("regular quiz edition", "uses the regular paper", "uses the alternate paper"),
    ),
    _scene(
        "homework_handins",
        "Two reports count homework assignments handed in by a class.",
        ("web portal uploads", "reads handins uploaded to the school website", "reads handins left in the paper tray"),
        ("early week coverage", "covers the days at the start of the week", "covers the days at the end of the week"),
    ),
    _scene(
        "concert_seats",
        "Two reports count seats filled at a concert hall performance.",
        ("ticket scan evidence", "relies on scanned tickets", "relies on usher headcounts"),
        ("lowest level coverage", "covers only the lowest seating level", "covers only the upper balcony"),
    ),
    _scene(
        "play_cues",
        "Two reports count lighting cues in a school play.",
        (
            "director script origin",
            "comes from the script kept by the director",
            "comes from the book kept by the stage manager",
        ),
        ("dress rehearsal timing", "is taken at the final practice run", "is taken at the first public show"),
    ),
    _scene(
        "paint_tubes",
        "Two reports count paint tubes in a studio supply room.",
        ("locked cabinet storage", "checks the cabinet kept under lock", "checks the shelves left open"),
        ("teacher counted stock", "is done by the teacher", "is done by the students"),
    ),
    _scene(
        "kiln_pieces",
        "Two reports count pottery pieces in a kiln load.",
        ("pre glaze counting", "is taken before the coating step", "is taken after the coating step"),
        ("sticker tag tracking", "labels each piece with an adhesive tag", "records pieces in a notebook"),
    ),
    _scene(
        "youth_goals",
        "Two reports count goals scored at a youth soccer tournament.",
        ("match official scoring", "comes from the match officials", "comes from club volunteers"),
        ("round robin coverage", "covers only the opening round robin games", "covers only the elimination games"),
    ),
    _scene(
        "practice_laps",
        "Two reports count laps swum by a swimmer during practice.",
        ("electronic display counting", "uses an electronic lap display", "uses a tally kept by the coach"),
        (
            "shallow end starts",
            "covers only laps started from the shallow end",
            "covers only laps started from the deep end",
        ),
    ),
    _scene(
        "club_ride_riders",
        "Two reports count riders at the start of a cycling club ride.",
        (
            "park entrance meeting point",
            "is taken where riders meet at the park entrance",
            "is taken where riders meet at the cafe",
        ),
        ("website sign up list", "relies on a list kept on a website", "relies on a list passed around on paper"),
    ),
    _scene(
        "tournament_aces",
        "Two reports count aces served at a tennis tournament.",
        ("radar tracking", "relies on radar equipment", "relies on notes by the umpire"),
        ("main arena coverage", "covers only the main arena", "covers only the smaller outer courts"),
    ),
    _scene(
        "wing_artifacts",
        "Two reports count artifacts on display in a museum wing.",
        (
            "curator catalog basis",
            "comes from the catalog maintained by curators",
            "comes from a walk through the galleries",
        ),
        ("antiquities coverage", "covers only ancient objects", "covers only modern objects"),
    ),
    _scene(
        "stockroom_jackets",
        "Two reports count jackets in a clothing store stockroom.",
        ("barcode gun counting", "uses a handheld barcode reader", "uses tallies on a clipboard"),
        ("rear wall rack coverage", "covers only racks along the rear wall", "covers only racks down the middle aisle"),
    ),
    _scene(
        "story_hour",
        "Two reports count attendees at a library story hour.",
        ("handwritten sign in tally", "comes from names written at the entrance", "comes from automatic door counters"),
        ("toddler attendance", "looks only at the youngest children", "looks only at the older children"),
    ),
    _scene(
        "kitchen_eggs",
        "Two reports count eggs used in a restaurant kitchen over a week.",
        (
            "supplier invoice basis",
            "comes from bills sent by the egg supplier",
            "comes from what the cooks wrote down on use",
        ),
        ("weekend week start", "begins each week on a weekend day", "begins each week on a weekday"),
    ),
    _scene(
        "depot_trucks",
        "Two reports count trucks arriving at a depot.",
        ("main entrance counting", "is taken at the main entrance", "is taken at the back entrance"),
        ("unloaded truck definition", "counts a truck once its cargo is off", "counts a truck as soon as it drives in"),
    ),
    _scene(
        "station_departures",
        "Two reports count train departures from a station.",
        (
            "published timetable basis",
            "follows the schedule given to passengers",
            "follows the log kept by the signal box",
        ),
        (
            "stopping train platforms",
            "covers only platforms serving stopping trains",
            "covers only platforms serving fast trains",
        ),
    ),
)
