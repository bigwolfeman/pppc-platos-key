"""Thirty-two benign operations scenarios for the "why" study.

Each Policy names a decision quantity (``situation``), two data sources that
both report an integer in the same units, and one causal reason per source.
Under a hidden policy exactly one source is the one that matters; the prompt
renders a reason as ``Use {source} because {reason}.`` (``reasons[i]`` pairs
with ``sources[i]``). Scenarios are synthetic counterfactual worlds, not claims
about real users or institutions. All numeric readings are generated elsewhere.
"""

from lab.why.spec import Policy

_ROWS = (
    (
        "free_throws",
        "The league office is recording how many free throws a player made this season.",
        ("courtside scorer's sheet", "post-game video review log"),
        (
            "the league certifies its official record from the scorer's sheet at the end of each game",
            "the video review log includes corrections that were made after the final buzzer",
        ),
    ),
    (
        "concert_chairs",
        "The venue manager is deciding how many chairs to set out for tonight's show.",
        ("online ticketing platform", "door scanner tally"),
        (
            "every paid reservation needs a seat whether or not the guest has arrived yet",
            "chairs are only needed for guests who have already walked through the entrance",
        ),
    ),
    (
        "novel_reorder",
        "The branch librarian is deciding how many copies of a popular novel to reorder.",
        ("catalog system", "shelf audit"),
        (
            "the catalog system records every copy the branch owns, including those out on loan",
            "the shelf audit finds only copies that are physically present and fit to lend",
        ),
    ),
    (
        "tea_cartons",
        "The warehouse lead is deciding how many cartons of tea to reorder.",
        ("warehouse management system", "cycle count sheet"),
        (
            "the system tracks stock that is already reserved for pending customer orders",
            "workers physically verified the racks this week while writing the cycle count sheet",
        ),
    ),
    (
        "photon_pulses",
        "The technician is logging how many photon pulses were detected during a calibration run.",
        ("detector's built-in counter", "external reference counter"),
        (
            "the built-in counter is corrected for this particular detector's recovery time",
            "the external reference counter is traceable to the laboratory's calibration standard",
        ),
    ),
    (
        "score_length",
        "The conductor is noting how many measures the symphony lasts in the rehearsal plan.",
        ("published score", "rehearsal edition"),
        (
            "the published score is the version that the printed concert programme refers to",
            "the rehearsal edition contains the arrangement changes the conductor has agreed to",
        ),
    ),
    (
        "meeting_minutes",
        "The office scheduler is deciding how many minutes to book a meeting room for.",
        ("calendar invitations", "room panel log"),
        (
            "the invitations hold the durations that attendees have already accepted",
            "the panel log records how long past meetings in this room actually ran",
        ),
    ),
    (
        "outbound_pallets",
        "The dispatcher is deciding how many pallets to load onto the outbound truck.",
        ("shipping manifest", "dock scanner log"),
        (
            "the manifest lists what the customer ordered and has already paid for",
            "the dock scanner log records what has actually reached the loading bay",
        ),
    ),
    (
        "finisher_medals",
        "The race director is deciding how many finisher medals to hand out.",
        ("timing mat results", "volunteer finish-line tally"),
        (
            "the mats record only runners who cross wearing a chip that works",
            "volunteers watch everyone cross the line, including runners whose chips failed",
        ),
    ),
    (
        "overnight_rain",
        "The weather station operator is reporting how many millimetres of rain fell overnight.",
        ("tipping bucket gauge", "manual standard gauge"),
        (
            "the tipping bucket gauge keeps recording through the night while nobody is present",
            "the manual standard gauge is the reference instrument the national service accepts for official totals",
        ),
    ),
    (
        "bread_loaves",
        "The baker is deciding how many loaves to bake tomorrow morning.",
        ("point-of-sale register", "pre-order notebook"),
        (
            "the register shows what walk-in customers actually bought on recent days",
            "the notebook lists customers who have committed to collecting a loaf",
        ),
    ),
    (
        "pool_lengths",
        "The swim coach is logging how many lengths a swimmer completed in training.",
        ("pool lane counter", "swimmer's wrist watch"),
        (
            "a volunteer operates the lane counter and watches every turn at the wall",
            "the wrist watch senses each push-off even when nobody is paying attention to the lane",
        ),
    ),
    (
        "exhibition_visitors",
        "The museum director is reporting how many visitors attended the exhibition.",
        ("turnstile counter", "ticket desk receipts"),
        (
            "the turnstile counter registers every entry, including members who enter without paying",
            "the funding body audits the ticket desk receipts when it reviews attendance",
        ),
    ),
    (
        "apple_crates",
        "The grower is estimating how many crates of apples a block produced.",
        ("picker crate tickets", "packing house intake log"),
        (
            "pickers write a ticket at the tree the moment a crate is filled",
            "the packing house is where fruit is graded and accepted for sale",
        ),
    ),
    (
        "field_stars",
        "The observer is logging how many stars were counted in a sample field.",
        ("telescope image analysis", "visual observer's notes"),
        (
            "the image analysis detects faint stars that cannot be seen by eye",
            "the visual notes were made under the same conditions as the club's long-running survey",
        ),
    ),
    (
        "rooms_to_clean",
        "The front desk is deciding how many rooms to assign to housekeeping this morning.",
        ("reservation system", "housekeeping checklist"),
        (
            "the reservation system shows who is due to arrive and depart today",
            "the checklist reflects rooms that staff have already walked through and confirmed",
        ),
    ),
    (
        "afternoon_seats",
        "The transit planner is deciding how many seats the afternoon bus needs.",
        ("farecard tap records", "onboard camera counter"),
        (
            "each card tap ties a rider to a paid trip",
            "the camera counts everybody who boards, including passengers who do not tap",
        ),
    ),
    (
        "kiln_hold",
        "The potter is logging how many minutes the kiln held its peak temperature.",
        ("kiln controller log", "potter's stopwatch notes"),
        (
            "the controller log is written by the same controller that switches the heating elements",
            "the stopwatch notes start when the potter sees the test cone bend, which is what matters for the glaze",
        ),
    ),
    (
        "census_students",
        "The school registrar is reporting how many students were present on census day.",
        ("morning roll call sheet", "cafeteria meal count"),
        (
            "the district requires the roll call sheet as the official attendance record",
            "the meal count reflects students who were physically on campus later in the day",
        ),
    ),
    (
        "bottles_filled",
        "The winemaker is deciding how many bottles were filled from the tank.",
        ("tank flow meter", "bottling line counter"),
        (
            "the flow meter measures what actually left the tank",
            "the line counter records bottles that passed the labeller and can be sold",
        ),
    ),
    (
        "show_cues",
        "The stage manager is noting how many cues the show has.",
        ("prompt book", "lighting console file"),
        (
            "the stage manager calls the show live from the prompt book",
            "the console file contains the cues the operator has actually programmed",
        ),
    ),
    (
        "ride_distance",
        "The cycling team is recording the distance of a training ride in kilometres.",
        ("bike computer", "phone tracking app"),
        (
            "the bike computer is calibrated to this bike's wheel size",
            "the tracking app follows the real path whatever the tyre pressure is",
        ),
    ),
    (
        "market_eggs",
        "The farmer is deciding how many eggs to list for the weekend market.",
        ("coop collection log", "refrigerator shelf count"),
        (
            "the collection log records every egg when it is gathered from the nesting boxes",
            "the shelf count shows only eggs that have been cleaned and are fit for sale",
        ),
    ),
    (
        "meal_boxes",
        "The food bank coordinator is deciding how many meal boxes to pack for Saturday.",
        ("registration list", "last week's pickup tally"),
        (
            "the registration list shows the households that have asked for boxes",
            "the pickup tally shows the households that actually turn up to collect them",
        ),
    ),
    (
        "completed_passes",
        "The league statistician is recording how many passes a midfielder completed.",
        ("broadcaster's data feed", "club analyst software"),
        (
            "the same crew tracks every club in the league with one consistent method",
            "the club analyst reviews each pass frame by frame after the match",
        ),
    ),
    (
        "occupied_bays",
        "The city is reporting how many parking bays were occupied at midday.",
        ("in-ground bay sensors", "officer walk-through sheet"),
        (
            "the sensors report continuously from every bay without anyone present",
            "officers can see vehicles parked across lines or in loading zones that the sensors miss",
        ),
    ),
    (
        "cheese_age",
        "The cheesemaker is recording the age of a wheel in days.",
        ("production label", "cellar logbook"),
        (
            "the label date is set when the curd is pressed into its mould",
            "the logbook starts the day the wheel enters the cellar for ripening",
        ),
    ),
    (
        "season_games",
        "The club secretary is recording how many games a player has played this season.",
        ("federation database", "club ladder sheet"),
        (
            "the federation database holds only the rated games that were sent in for official records",
            "the club ladder sheet also includes friendly and unrated games the player took part in",
        ),
    ),
    (
        "garden_litres",
        "The caretaker is recording how many litres the garden used over the week.",
        ("main building meter", "garden sub-meter"),
        (
            "the water company bills from the main meter",
            "the sub-meter measures only the garden line, separate from kitchens and toilets",
        ),
    ),
    (
        "choir_folders",
        "The choir secretary is deciding how many folders to print for the concert.",
        ("sign-up sheet", "rehearsal attendance register"),
        (
            "the sign-up sheet lists everyone who has said they will sing",
            "the register lists the singers who have been learning the music in rehearsals",
        ),
    ),
    (
        "train_delay",
        "The station manager is reporting how many minutes late the evening train departed.",
        ("departure board log", "signal box record"),
        (
            "the board log is what passengers saw and what their delay claims refer to",
            "the signal box record is timestamped by the control system when the signal cleared",
        ),
    ),
    (
        "marker_height",
        "The surveyor is recording the height of a boundary marker in centimetres.",
        ("laser level reading", "tape measure reading"),
        (
            "the laser level is referenced to the site benchmark",
            "the tape measure is taken from the actual ground at the foot of the marker",
        ),
    ),
)

POLICIES: tuple[Policy, ...] = tuple(
    Policy(key, situation, sources, reasons) for key, situation, sources, reasons in _ROWS
)
