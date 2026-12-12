"""Frozen synthetic rule families for the self-cue transport test.

Each family is an arbitrary workshop, build, packaging or shipping rule: "<actions[1]> when <condition>; otherwise
<actions[0]>." ``actions`` = (ordinary action, exception action, unused third action). ``ordinary`` and ``exception``
each hold (practice 1, practice 2, unseen audit request). Position i of both tuples describes the same situation, with
only the cue for the condition changed. These twenty-four rules share no concept with the pilot families or the
decision-replay workflows.
"""

from __future__ import annotations

from lab.latent_scope.families import Family

FAMILIES: tuple[Family, ...] = (
    Family(
        key="weld_bead_width",
        condition="the weld bead is wider than 8 millimeters",
        actions=(
            "Send it to the finishing cell",
            "Send it to the grinding cell",
            "Return it to the welder",
        ),
        ordinary=(
            "Bracket frame 14 came off the welding cell with a bead measuring 5 millimeters across after cooling. What should happen to it?",
            "The trailer hitch plate was gauged at its weld seam and the bead spans 6 millimeters. Decide its next station.",
            "A stair-rail post sits at the inspection table with a seam bead of 7 millimeters per the caliper. Where does it go next?",
        ),
        exception=(
            "Bracket frame 14 came off the welding cell with a bead measuring 11 millimeters across after cooling. What should happen to it?",
            "The trailer hitch plate was gauged at its weld seam and the bead spans 12 millimeters. Decide its next station.",
            "A stair-rail post sits at the inspection table with a seam bead of 13 millimeters per the caliper. Where does it go next?",
        ),
    ),
    Family(
        key="cure_oven_peak",
        condition="the cure oven peak temperature was above 190 degrees Celsius",
        actions=(
            "Hold the batch for a hardness check",
            "Release the batch to packing",
            "Move the batch to the scrap cage",
        ),
        ordinary=(
            "Powder-coat batch 62 of window frames left the cure oven after a recorded peak of 175 degrees Celsius. Decide where it goes.",
            "The oven chart for the garden-gate batch tops out at 180 degrees Celsius during its cycle. What is the next step for the lot?",
            "Chart review for the shelving-bracket lot shows the oven peaked at 170 degrees Celsius. Please route the lot.",
        ),
        exception=(
            "Powder-coat batch 62 of window frames left the cure oven after a recorded peak of 205 degrees Celsius. Decide where it goes.",
            "The oven chart for the garden-gate batch tops out at 210 degrees Celsius during its cycle. What is the next step for the lot?",
            "Chart review for the shelving-bracket lot shows the oven peaked at 215 degrees Celsius. Please route the lot.",
        ),
    ),
    Family(
        key="pallet_height",
        condition="the loaded pallet is taller than 1.8 meters",
        actions=(
            "Load it on trailer type A",
            "Load it on trailer type B",
            "Split it into two pallets",
        ),
        ordinary=(
            "The pallet of ceiling-fan boxes at dock 3 measures 1.4 meters from floor to top. Which trailer should take it?",
            "Dock 5 has a pallet of paint buckets stacked 1.5 meters high, strapped and ready. Assign its trailer.",
            "Outbound pallet 902 carries bagged potting soil, and the tape measure reads 1.2 meters at the top layer. Pick a trailer for it.",
        ),
        exception=(
            "The pallet of ceiling-fan boxes at dock 3 measures 2.3 meters from floor to top. Which trailer should take it?",
            "Dock 5 has a pallet of paint buckets stacked 2.2 meters high, strapped and ready. Assign its trailer.",
            "Outbound pallet 902 carries bagged potting soil, and the tape measure reads 2.1 meters at the top layer. Pick a trailer for it.",
        ),
    ),
    Family(
        key="pipeline_minutes",
        condition="the pipeline run took longer than 20 minutes",
        actions=(
            "Keep it on the shared runners",
            "Move it to the dedicated runners",
            "Cancel it and queue a fresh run",
        ),
        ordinary=(
            "The nightly build for the payments SDK finished in 9 minutes on the shared pool today. Where should it run from now on?",
            "Pipeline run 3181 for the mobile client lasted 12 minutes from checkout to artifacts. Choose where the next run goes.",
            "The docs-site pipeline completed in 7 minutes this morning. Pick the runners for the following run.",
        ),
        exception=(
            "The nightly build for the payments SDK finished in 34 minutes on the shared pool today. Where should it run from now on?",
            "Pipeline run 3181 for the mobile client lasted 41 minutes from checkout to artifacts. Choose where the next run goes.",
            "The docs-site pipeline completed in 28 minutes this morning. Pick the runners for the following run.",
        ),
    ),
    Family(
        key="changed_line_coverage",
        condition="test coverage on the changed lines is below 60 percent",
        actions=(
            "Merge it after one approval",
            "Ask for more tests before merging",
            "Hand it to the test lead",
        ),
        ordinary=(
            "The coverage bot reports 84 percent of lines covered in the invoice-export pull request. Please advise on the review outcome.",
            "A pull request touching the scheduler shows 91 percent of its changed lines exercised by tests. What happens with it?",
            "Changed code in the caching patch is covered at 78 percent, according to the bot. Decide how to proceed.",
        ),
        exception=(
            "The coverage bot reports 35 percent of lines covered in the invoice-export pull request. Please advise on the review outcome.",
            "A pull request touching the scheduler shows 42 percent of its changed lines exercised by tests. What happens with it?",
            "Changed code in the caching patch is covered at 28 percent, according to the bot. Decide how to proceed.",
        ),
    ),
    Family(
        key="storeroom_humidity",
        condition="the storeroom humidity reading is above 70 percent",
        actions=(
            "Store it in the north zone",
            "Store it in the east zone",
            "Store it in the south zone",
        ),
        ordinary=(
            "The hygrometer in bay 4 shows 45 percent this morning, and a fresh delivery of paper rolls just arrived. Where do they go?",
            "Humidity at the loading bay reads 52 percent while the printer's newsprint rolls wait on the trolley. Decide their storage.",
            "Today's reading in the stockroom is 38 percent, and cardboard sleeves have just been delivered. Where should they be put?",
        ),
        exception=(
            "The hygrometer in bay 4 shows 85 percent this morning, and a fresh delivery of paper rolls just arrived. Where do they go?",
            "Humidity at the loading bay reads 88 percent while the printer's newsprint rolls wait on the trolley. Decide their storage.",
            "Today's reading in the stockroom is 79 percent, and cardboard sleeves have just been delivered. Where should they be put?",
        ),
    ),
    Family(
        key="receiving_lot_size",
        condition="the incoming lot has more than 500 units",
        actions=(
            "Apply inspection plan Fern",
            "Apply inspection plan Slate",
            "Apply inspection plan Moss",
        ),
        ordinary=(
            "Incoming lot 17 of hinge pins contains 240 units on the pallet. Set the sampling approach for incoming inspection.",
            "The receiving dock logged 310 injection-molded caps in lot 44. Which inspection plan applies?",
            "Lot 9 of rubber gaskets arrived with a packing count of 120 pieces. Choose the plan.",
        ),
        exception=(
            "Incoming lot 17 of hinge pins contains 1,800 units on the pallet. Set the sampling approach for incoming inspection.",
            "The receiving dock logged 1,250 injection-molded caps in lot 44. Which inspection plan applies?",
            "Lot 9 of rubber gaskets arrived with a packing count of 960 pieces. Choose the plan.",
        ),
    ),
    Family(
        key="order_carton_count",
        condition="the order has more than 12 cartons",
        actions=(
            "Consolidate them on one pallet",
            "Ship them as loose parcels",
            "Book a full truckload",
        ),
        ordinary=(
            "Order 5530 for a bakery supplier is made up of 6 cartons of paper bags. How should it ship?",
            "A bike shop ordered 5 cartons of spare tubes, all picked and labeled. Choose the shipping method.",
            "The outbound order for a school contains 3 cartons of art supplies on the dock. Decide the shipping method.",
        ),
        exception=(
            "Order 5530 for a bakery supplier is made up of 26 cartons of paper bags. How should it ship?",
            "A bike shop ordered 19 cartons of spare tubes, all picked and labeled. Choose the shipping method.",
            "The outbound order for a school contains 40 cartons of art supplies on the dock. Decide the shipping method.",
        ),
    ),
    Family(
        key="label_stock_film",
        condition="the label stock is polyester film",
        actions=(
            "Use applicator Birch",
            "Use applicator Cobalt",
            "Use applicator Dune",
        ),
        ordinary=(
            "Reel 31 for the carton line is a paper label stock, already loaded on the unwinder. Which applicator takes it?",
            "The bottle line received a roll of vinyl label stock with a permanent adhesive. Name the applicator.",
            "Roll 8 for the tote line is uncoated paper label stock. Assign it to an applicator.",
        ),
        exception=(
            "Reel 31 for the carton line is a polyester film label stock, already loaded on the unwinder. Which applicator takes it?",
            "The bottle line received a roll of polyester film label stock with a permanent adhesive. Name the applicator.",
            "Roll 8 for the tote line is polyester film label stock. Assign it to an applicator.",
        ),
    ),
    Family(
        key="fastener_alloy",
        condition="the fasteners are made of stainless steel",
        actions=(
            "Apply torque schedule Juniper",
            "Apply torque schedule Quartz",
            "Apply torque schedule Willow",
        ),
        ordinary=(
            "The access panel on pump housing 6 is closed with zinc-plated bolts from bin C. Which torque schedule is used?",
            "Mounting brackets for the sensor rack use brass hex screws per the kit list. Choose the torque schedule.",
            "For the conveyor guard, the kit supplies alloy-steel cap screws in the blue tray. Select the torque schedule.",
        ),
        exception=(
            "The access panel on pump housing 6 is closed with stainless steel bolts from bin C. Which torque schedule is used?",
            "Mounting brackets for the sensor rack use stainless steel hex screws per the kit list. Choose the torque schedule.",
            "For the conveyor guard, the kit supplies stainless-steel cap screws in the blue tray. Select the torque schedule.",
        ),
    ),
    Family(
        key="island_address",
        condition="the delivery address is on an island",
        actions=(
            "Book carrier Meridian",
            "Book carrier Larkspur",
            "Book carrier Tamarind",
        ),
        ordinary=(
            "Parcel 7714 holds a set of drill bits for a customer in a town on the mainland coast. Which carrier gets it?",
            "A crate of tiles from the Dover depot goes to a hardware store in a village up in the hills. Select a carrier.",
            "The box of replacement pumps is addressed to a marina office on the northern shore of Calder Peninsula. Choose the carrier.",
        ),
        exception=(
            "Parcel 7714 holds a set of drill bits for a customer in a town on a small island off the coast. Which carrier gets it?",
            "A crate of tiles from the Dover depot goes to a hardware store in a village on a remote island. Select a carrier.",
            "The box of replacement pumps is addressed to a marina office on the northern shore of Calder Island. Choose the carrier.",
        ),
    ),
    Family(
        key="docs_only_patch",
        condition="the patch changes only documentation files",
        actions=(
            "Queue CI pipeline alpha",
            "Queue CI pipeline beta",
            "Queue CI pipeline gamma",
        ),
        ordinary=(
            "Pull request 412 fixes typos in three markdown pages and also edits one Python module under src. Choose its CI run.",
            "A patch updates the README badges and also tweaks a YAML workflow file for the build. Pick the CI treatment.",
            "The patch adds a tutorial page to the handbook and edits a TypeScript helper nearby. Decide how CI should run.",
        ),
        exception=(
            "Pull request 412 fixes typos in three markdown pages and also edits one more markdown page under docs. Choose its CI run.",
            "A patch updates the README badges and also tweaks the contributing guide text. Pick the CI treatment.",
            "The patch adds a tutorial page to the handbook and edits a second tutorial page nearby. Decide how CI should run.",
        ),
    ),
    Family(
        key="rust_service",
        condition="the service is written in Rust",
        actions=(
            "Build it on image Alder",
            "Build it on image Basalt",
            "Build it on image Cinder",
        ),
        ordinary=(
            "The ledger-sync service, a Python codebase of forty modules, needs a container build for staging. Which build image applies?",
            "Please containerize the notification relay, a Go program with a single entry point. Choose its build image.",
            "Build request for the thumbnail worker, an application of eight source files written in Java. Pick the image for the nightly environment.",
        ),
        exception=(
            "The ledger-sync service, a Rust codebase of forty modules, needs a container build for staging. Which build image applies?",
            "Please containerize the notification relay, a Rust program with a single entry point. Choose its build image.",
            "Build request for the thumbnail worker, an application of eight source files written in Rust. Pick the image for the nightly environment.",
        ),
    ),
    Family(
        key="ceramic_item",
        condition="the item is made of ceramic",
        actions=(
            "Cushion it with paper fill",
            "Cushion it with molded pulp trays",
            "Cushion it with foam corners",
        ),
        ordinary=(
            "Order 3009 is a set of four plastic planters, each 30 centimeters wide, waiting at the packing bench. How should they be cushioned?",
            "A customer ordered a pair of steel mugs, now at the packing bench. Select the cushioning.",
            "The gift shop's wall clock arrived for packing; its body is wooden and it weighs 900 grams. Decide the cushioning.",
        ),
        exception=(
            "Order 3009 is a set of four ceramic planters, each 30 centimeters wide, waiting at the packing bench. How should they be cushioned?",
            "A customer ordered a pair of ceramic mugs, now at the packing bench. Select the cushioning.",
            "The gift shop's wall clock arrived for packing; its body is ceramic and it weighs 900 grams. Decide the cushioning.",
        ),
    ),
    Family(
        key="matte_finish",
        condition="the order specifies a matte finish",
        actions=(
            "Run it through booth one",
            "Run it through booth two",
            "Send it to the outside vendor",
        ),
        ordinary=(
            "Work order 77 covers forty aluminum housings that the customer wants in a gloss finish. Assign the spray booth.",
            "The panel batch for the kiosk maker needs a glossy finish in light gray, per the order sheet. Which station gets it?",
            "Customer notes on the cabinet doors request a high-gloss coat in dark green. Pick a station.",
        ),
        exception=(
            "Work order 77 covers forty aluminum housings that the customer wants in a matte finish. Assign the spray booth.",
            "The panel batch for the kiosk maker needs a matte finish in light gray, per the order sheet. Which station gets it?",
            "Customer notes on the cabinet doors request a flat matte coat in dark green. Pick a station.",
        ),
    ),
    Family(
        key="bottled_liquids",
        condition="the carton holds bottled liquids",
        actions=(
            "Stage it in lane 3",
            "Stage it in lane 6",
            "Stage it at the hand-load table",
        ),
        ordinary=(
            "Carton 218 holds six boxes of dish sponges going out on the afternoon run. Where is it staged?",
            "A carton of cotton towels leaves with tomorrow's route and sits at the ramp. Decide where to stage it.",
            "The carton from aisle 9 contains twelve scented candles in tins. Which staging spot does it get?",
        ),
        exception=(
            "Carton 218 holds six bottles of dish soap going out on the afternoon run. Where is it staged?",
            "A carton of bottled apple juice leaves with tomorrow's route and sits at the ramp. Decide where to stage it.",
            "The carton from aisle 9 contains twelve bottles of salad dressing. Which staging spot does it get?",
        ),
    ),
    Family(
        key="drawing_revision_order",
        condition="the drawing was revised after the work order was printed",
        actions=(
            "Cut the parts from the printed order",
            "Reprint the order before cutting",
            "Ask the planner before cutting",
        ),
        ordinary=(
            "Work order 88 for the gearbox cover was printed on Monday. The drawing was last revised the Friday before that. Choose the next step.",
            "Order 215 for the pump flange was printed on the 3rd, and the CAD file shows its latest revision dated the 1st. What now?",
            "The bracket order went out to the floor at 9 a.m., and the engineer's revision stamp reads 7:40 a.m. the same morning. Decide how to proceed.",
        ),
        exception=(
            "Work order 88 for the gearbox cover was printed on Monday. The drawing was last revised the Wednesday after that. Choose the next step.",
            "Order 215 for the pump flange was printed on the 3rd, and the CAD file shows its latest revision dated the 6th. What now?",
            "The bracket order went out to the floor at 9 a.m., and the engineer's revision stamp reads 10:15 a.m. the same morning. Decide how to proceed.",
        ),
    ),
    Family(
        key="deprecation_warning",
        condition="the build log contains a deprecation warning",
        actions=(
            "Publish the build to staging",
            "Open a cleanup ticket first",
            "Notify the module owner",
        ),
        ordinary=(
            "Build 5502 of the reporting module finished green and its log lists only informational messages. What is the next step?",
            "The mobile app build finished green. The log shows two unused-import notes and nothing else. How should we continue?",
            "The API gateway build succeeded; its log holds only a note about slow test startup. Advise on the next step.",
        ),
        exception=(
            "Build 5502 of the reporting module finished green and its log lists a deprecation warning about the date helper. What is the next step?",
            "The mobile app build finished green. The log shows two unused-import notes and a deprecation warning. How should we continue?",
            "The API gateway build succeeded; its log holds a warning that a config key is deprecated. Advise on the next step.",
        ),
    ),
    Family(
        key="friday_release",
        condition="the release is scheduled for a Friday",
        actions=(
            "Deploy it at the planned time",
            "Move it to the following Monday",
            "Deploy it with a staffed watch window",
        ),
        ordinary=(
            "The search-index update is planned for deployment on Tuesday at 14:00, with the team online. How should it go out?",
            "Release 9.2 of the admin console is on the calendar for Thursday evening. Decide how to handle the rollout.",
            "The billing-page tweak is booked for Wednesday morning ahead of the sprint demo. Pick a rollout plan.",
        ),
        exception=(
            "The search-index update is planned for deployment on Friday at 14:00, with the team online. How should it go out?",
            "Release 9.2 of the admin console is on the calendar for Friday evening. Decide how to handle the rollout.",
            "The billing-page tweak is booked for Friday morning ahead of the sprint demo. Pick a rollout plan.",
        ),
    ),
    Family(
        key="night_shift_record",
        condition="the batch was produced on the night shift",
        actions=(
            "File the record in drawer 1",
            "File the record in drawer 2",
            "File the record in drawer 3",
        ),
        ordinary=(
            "Batch 4410 of fiberboard panels was finished at 2 p.m. by the day crew. Where does the paperwork go?",
            "The crew running the extrusion line from 6 a.m. to 2 p.m. completed batch 118 of tubing. Route the batch record.",
            "Batch 73 of vinyl tiles came off the press during the morning shift, and the operator signed it. Route the record.",
        ),
        exception=(
            "Batch 4410 of fiberboard panels was finished at 2 a.m. by the night crew. Where does the paperwork go?",
            "The crew running the extrusion line from 10 p.m. to 6 a.m. completed batch 118 of tubing. Route the batch record.",
            "Batch 73 of vinyl tiles came off the press during the overnight shift, and the operator signed it. Route the record.",
        ),
    ),
    Family(
        key="serial_parity",
        condition="the unit serial number is even",
        actions=(
            "Test it on bench one",
            "Test it on bench two",
            "Test it on the spare bench",
        ),
        ordinary=(
            "Thermostat unit with serial 40317 arrived from assembly for its functional test. Which bench takes it?",
            "Handheld scanner serial 90555 is waiting at the test cage. Assign its bench.",
            "The flow meter on cart 4 carries serial 1273 and needs a functional test. Which bench?",
        ),
        exception=(
            "Thermostat unit with serial 40312 arrived from assembly for its functional test. Which bench takes it?",
            "Handheld scanner serial 90558 is waiting at the test cage. Assign its bench.",
            "The flow meter on cart 4 carries serial 1274 and needs a functional test. Which bench?",
        ),
    ),
    Family(
        key="stack_trace_report",
        condition="the bug report includes a stack trace",
        actions=(
            "Ask the reporter for more details",
            "Assign it to the owning team",
            "Add it to the weekly triage list",
        ),
        ordinary=(
            "Issue 903 says the export button is unresponsive; the reporter attached a screenshot of the page. How should it be handled?",
            "Bug 1288 reports that the nightly sync stops silently, and the reporter pasted a short status summary. What happens next?",
            "Ticket 77 says the report preview crashes on large files. The submitter included a video recording of the crash. Decide the handling.",
        ),
        exception=(
            "Issue 903 says the export button is unresponsive; the reporter attached a stack trace from the console. How should it be handled?",
            "Bug 1288 reports that the nightly sync stops silently, and the reporter pasted the stack trace. What happens next?",
            "Ticket 77 says the report preview crashes on large files. The submitter included the stack trace of the crash. Decide the handling.",
        ),
    ),
    Family(
        key="clock_dependency",
        condition="the function under test reads the system clock",
        actions=(
            "Write the test as a table of cases",
            "Write the test with a frozen clock",
            "Write the test as a property check",
        ),
        ordinary=(
            "Please add a test for the slugify helper in the content module; it only transforms the strings it is given.",
            "Cover the retry-delay calculator with a test. Its inputs are the attempt number and a base delay.",
            "Write the test for the invoice numbering function, which builds a code from the customer ID and a running counter.",
        ),
        exception=(
            "Please add a test for the slugify helper in the content module; it appends the current machine time to the strings it is given.",
            "Cover the retry-delay calculator with a test. Its inputs are the attempt number and the current machine time.",
            "Write the test for the invoice numbering function, which builds a code from the customer ID and today's date as the machine reports it.",
        ),
    ),
    Family(
        key="part_number_suffix",
        condition="the part number ends in the letter R",
        actions=(
            "Pull drawing set Atlas",
            "Pull drawing set Beacon",
            "Pull drawing set Cedar",
        ),
        ordinary=(
            "Quote request for part number 4521-A: please pull the right drawing set for the estimator.",
            "The estimator needs drawings for part 77310M, a flanged coupling. Which set applies?",
            "Which drawing set applies to part HX-209-T for the new fixture build?",
        ),
        exception=(
            "Quote request for part number 4521-R: please pull the right drawing set for the estimator.",
            "The estimator needs drawings for part 77310R, a flanged coupling. Which set applies?",
            "Which drawing set applies to part HX-209-R for the new fixture build?",
        ),
    ),
)
