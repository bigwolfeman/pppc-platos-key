"""Frozen synthetic rule families for the self-cue study.

Same layout as the latent-scope pilot: ``actions`` = (ordinary action, exception action, unused third action);
``ordinary`` and ``exception`` each hold (practice 1, practice 2, final request), with position i describing the
same situation and only the cue for the condition changed. These twenty-four workflows come from publishing, media
production, libraries, museums, education, events and clerical operations; none reuses a pilot condition concept.
"""

from __future__ import annotations

from lab.latent_scope.families import Family

FAMILIES: tuple[Family, ...] = (
    Family(
        key="manuscript_length",
        condition="the manuscript is longer than 90,000 words",
        actions=(
            "Assign it to the Heron reading pool",
            "Assign it to the Marten reading pool",
            "Hold it for the acquisitions meeting",
        ),
        ordinary=(
            "Agent Okafor sent a debut novel, and its cover sheet gives a length of 62,000 words. Please route it for first reading.",
            "A memoir arrived from the Lindqvist agency, and the title page gives a count of 74,500 words. Please route it for first reading.",
            "The sea-fiction manuscript from Delgado and Pryce is logged at 58,300 words. Please route it for first reading.",
        ),
        exception=(
            "Agent Okafor sent a debut novel, and its cover sheet gives a length of 120,000 words. Please route it for first reading.",
            "A memoir arrived from the Lindqvist agency, and the title page gives a count of 103,000 words. Please route it for first reading.",
            "The sea-fiction manuscript from Delgado and Pryce is logged at 131,000 words. Please route it for first reading.",
        ),
    ),
    Family(
        key="print_binding",
        condition="the print order is for a hardcover edition",
        actions=(
            "Request the quote from Calder Press",
            "Request the quote from Ninefold Print",
            "Delay the order until Monday",
        ),
        ordinary=(
            "The order sheet for the Orchard Almanac lists 2,000 copies bound with a flexible card cover. Please start the print quote.",
            "The Harbor Cookbook reprint of 1,500 copies is to be bound with a flexible laminated cover. Please start the print quote.",
            "The poetry anthology Salt Lines needs 800 copies with sewn sections and a soft cover. Please start the print quote.",
        ),
        exception=(
            "The order sheet for the Orchard Almanac lists 2,000 copies bound with stiff cloth-covered boards. Please start the print quote.",
            "The Harbor Cookbook reprint of 1,500 copies is to be bound with stiff laminated boards. Please start the print quote.",
            "The poetry anthology Salt Lines needs 800 copies with sewn sections cased in rigid boards. Please start the print quote.",
        ),
    ),
    Family(
        key="color_plates",
        condition="the proof set contains full-color plates",
        actions=(
            "Send the proofs to the inline checker",
            "Send the proofs to the calibration desk",
            "Return the proofs to the typesetter",
        ),
        ordinary=(
            "Proofs for the Coastal Birds field guide arrived: 224 pages of text and line drawings, all printed in black ink only. Please send them on.",
            "The proof set for Mountain Herbs has 180 pages, and every page is printed in black ink alone. Please send it on.",
            "Proofs of the city walking guide came in at 96 pages, with maps and text printed in black only. Please send them on.",
        ),
        exception=(
            "Proofs for the Coastal Birds field guide arrived: 224 pages of text and line drawings, plus a middle section printed in full color. Please send them on.",
            "The proof set for Mountain Herbs has 180 pages, and a block of sixteen pages is printed in full color. Please send it on.",
            "Proofs of the city walking guide came in at 96 pages, with maps and text in black plus a glossy color photo section. Please send them on.",
        ),
    ),
    Family(
        key="reprint_corrections",
        condition="the reprint request comes with an author's list of corrections",
        actions=(
            "Schedule it for the Tuesday press slot",
            "Schedule it for the Thursday press slot",
            "Wait for the author's confirmation",
        ),
        ordinary=(
            "Reprint request for the Lantern Atlas, 1,200 copies, using the same files as the previous printing. Please schedule it.",
            "The Winter Kitchen cookbook needs 3,000 more copies, with the files unchanged from last time. Please schedule the press run.",
            "A reprint of the beekeeping primer is wanted in 900 copies, with every file as it was before. Please schedule the press run.",
        ),
        exception=(
            "Reprint request for the Lantern Atlas, 1,200 copies, with a one-page sheet of the author's corrections attached. Please schedule it.",
            "The Winter Kitchen cookbook needs 3,000 more copies, with the author's marked-up corrections attached. Please schedule the press run.",
            "A reprint of the beekeeping primer is wanted in 900 copies, along with the author's list of fixes to apply. Please schedule the press run.",
        ),
    ),
    Family(
        key="episode_runtime",
        condition="the episode runs longer than 45 minutes",
        actions=(
            "Encode it with profile Tern",
            "Encode it with profile Wren",
            "Send it back for trimming",
        ),
        ordinary=(
            "Podcast episode 31 of the Dockside series finished mastering with a total runtime of 28 minutes. Please queue it for encoding.",
            "The interview special wrapped at a runtime of 37 minutes and is ready to go. Please queue it for encoding.",
            "The mastered season-two finale has a total runtime of 33 minutes. Please queue it for encoding.",
        ),
        exception=(
            "Podcast episode 31 of the Dockside series finished mastering with a total runtime of 72 minutes. Please queue it for encoding.",
            "The interview special wrapped at a runtime of 61 minutes and is ready to go. Please queue it for encoding.",
            "The mastered season-two finale has a total runtime of 88 minutes. Please queue it for encoding.",
        ),
    ),
    Family(
        key="frame_orientation",
        condition="the footage was shot in portrait orientation",
        actions=(
            "Cut it in Suite Fern",
            "Cut it in Suite Quill",
            "Park it in the review folder",
        ),
        ordinary=(
            "Camera card 14 holds the lobby tour clip, filmed with the phone held sideways so the frame is wider than it is tall. Please assign it for cutting.",
            "The product teaser from Tuesday was filmed with the camera mounted horizontally, giving a wide frame. Please assign it for cutting.",
            "The harbor b-roll was captured with the horizon running left to right across a wide frame. Please assign it for cutting.",
        ),
        exception=(
            "Camera card 14 holds the lobby tour clip, filmed with the phone held upright so the frame is taller than it is wide. Please assign it for cutting.",
            "The product teaser from Tuesday was filmed with the camera mounted vertically, giving a tall frame. Please assign it for cutting.",
            "The harbor b-roll was captured with the camera turned on its side, so the horizon runs up a tall frame. Please assign it for cutting.",
        ),
    ),
    Family(
        key="music_bed",
        condition="the rough cut has a music track under the voiceover",
        actions=(
            "Book it into mix session 3",
            "Book it into mix session 5",
            "Hold it for the producer",
        ),
        ordinary=(
            "The rough cut of the museum promo has a voiceover over silence, with no music anywhere. Please book it for mixing.",
            "In the rough cut of the bakery documentary, the narrator speaks over natural room sound only. Please book it for mixing.",
            "The rough cut of the lecture trailer has narration alone, with the soundtrack left empty. Please book it for mixing.",
        ),
        exception=(
            "The rough cut of the museum promo has a voiceover over a soft jazz track running underneath. Please book it for mixing.",
            "In the rough cut of the bakery documentary, the narrator speaks over a licensed piano track. Please book it for mixing.",
            "The rough cut of the lecture trailer has narration with a swelling orchestral track beneath it. Please book it for mixing.",
        ),
    ),
    Family(
        key="renewal_history",
        condition="the item has already been renewed at least twice",
        actions=(
            "Apply loan code R1",
            "Apply loan code R2",
            "Place a courtesy note on the account",
        ),
        ordinary=(
            "A patron asks to keep River Maps of the Delta a while longer, and its record shows it has never been renewed. Please process the request.",
            "The loan on Basic Soldering is almost up, and the record shows one earlier renewal. Please process the request.",
            "A patron wants more time with The Weaver's Handbook, which has been renewed only once so far. Please process the request.",
        ),
        exception=(
            "A patron asks to keep River Maps of the Delta a while longer, and its record shows it has been renewed three times. Please process the request.",
            "The loan on Basic Soldering is almost up, and the record shows four earlier renewals. Please process the request.",
            "A patron wants more time with The Weaver's Handbook, which has been renewed five times so far. Please process the request.",
        ),
    ),
    Family(
        key="donation_contents",
        condition="the donated carton holds magazines",
        actions=(
            "Take it to Workroom 2",
            "Take it to Workroom 6",
            "Leave it at the front desk",
        ),
        ordinary=(
            "A donor left a carton at the desk filled with paperback novels from the 1990s. Please see that it is handled.",
            "Two bags of children's picture books arrived this morning with a note from the school parent group. Please see that they are handled.",
            "A volunteer brought in a milk crate of hardcover cookbooks, tied with string. Please see that it is handled.",
        ),
        exception=(
            "A donor left a carton at the desk filled with glossy gardening magazines from the 1990s. Please see that it is handled.",
            "Two bags of back-issue decorating magazines arrived this morning with a note from the school parent group. Please see that they are handled.",
            "A volunteer brought in a milk crate of weekly news magazines, tied with string. Please see that it is handled.",
        ),
    ),
    Family(
        key="series_membership",
        condition="the catalog record belongs to a numbered series",
        actions=(
            "Apply label style K",
            "Apply label style M",
            "Send it back to the cataloger",
        ),
        ordinary=(
            "New acquisition Moon Garden by T. Reyes is a single stand-alone volume. Please prepare its shelf label.",
            "The Copper Orchard by J. Haas, a self-contained novel, just cleared processing. Please prepare its shelf label.",
            "The field guide Mosses of Lake Country arrived as a lone title with no series. Please prepare its shelf label.",
        ),
        exception=(
            "New acquisition Moon Garden by T. Reyes is volume 3 of a numbered series. Please prepare its shelf label.",
            "The Copper Orchard by J. Haas, book two of a numbered trilogy, just cleared processing. Please prepare its shelf label.",
            "The field guide Mosses of Lake Country arrived as number 9 in a numbered handbook series. Please prepare its shelf label.",
        ),
    ),
    Family(
        key="article_request",
        condition="the interlibrary request is for a journal article",
        actions=(
            "Submit it to the east desk",
            "Submit it to the west desk",
            "Ask the patron to narrow the request",
        ),
        ordinary=(
            "A patron wants a copy of the whole volume Tides of the Baltic from another library. Please send the request on.",
            "The researcher asked us to borrow the entire book Glass and Light from a partner collection. Please send the request on.",
            "A student needs the complete book Notes on Alpine Botany from a college library. Please send the request on.",
        ),
        exception=(
            "A patron wants a copy of the article Tides of the Baltic from a journal at another library. Please send the request on.",
            "The researcher asked us to get a single article, Glass and Light, from a partner collection's journal. Please send the request on.",
            "A student needs one journal article, Notes on Alpine Botany, from a college library. Please send the request on.",
        ),
    ),
    Family(
        key="loan_material",
        condition="the loan object is a textile",
        actions=(
            "Pack it in a type A crate",
            "Pack it in a type D crate",
            "Postpone packing until Friday",
        ),
        ordinary=(
            "Loan request 88 covers a glazed ceramic bowl from the regional collection. Please prepare it for shipment.",
            "The lender wants a pair of carved walnut chairs sent for the spring show. Please prepare them for shipment.",
            "The partner museum has asked for a cast bronze bell from the foyer display. Please prepare it for shipment.",
        ),
        exception=(
            "Loan request 88 covers a hand-woven wool tapestry from the regional collection. Please prepare it for shipment.",
            "The lender wants a pair of quilted cotton coverlets sent for the spring show. Please prepare them for shipment.",
            "The partner museum has asked for an indigo-dyed linen banner from the foyer display. Please prepare it for shipment.",
        ),
    ),
    Family(
        key="tour_party_size",
        condition="the tour party has more than twelve people",
        actions=(
            "Assign guide Ayo",
            "Assign guide Brun",
            "Offer a self-guided leaflet",
        ),
        ordinary=(
            "A reading club booked a Saturday visit, and 7 members are coming. Please arrange the guide.",
            "The retirement society confirmed 9 attendees for its Thursday gallery tour. Please arrange the guide.",
            "A neighborhood quilting circle plans a Sunday visit with 8 participants. Please arrange the guide.",
        ),
        exception=(
            "A reading club booked a Saturday visit, and 27 members are coming. Please arrange the guide.",
            "The retirement society confirmed 34 attendees for its Thursday gallery tour. Please arrange the guide.",
            "A neighborhood quilting circle plans a Sunday visit with 31 participants. Please arrange the guide.",
        ),
    ),
    Family(
        key="bilingual_panel",
        condition="the wall panel text appears in two languages",
        actions=(
            "Print it on matte stock",
            "Print it on satin stock",
            "Ask the curator to trim it",
        ),
        ordinary=(
            "The new panel for the pottery wall carries its description in English alone. Please send it to print.",
            "The label for the river painting has a single paragraph, written in English only. Please send it to print.",
            "The introductory panel for the coin gallery gives its text in one language, English. Please send it to print.",
        ),
        exception=(
            "The new panel for the pottery wall carries its description in English and Spanish side by side. Please send it to print.",
            "The label for the river painting has one paragraph in English and one in French. Please send it to print.",
            "The introductory panel for the coin gallery gives its text in both English and Portuguese. Please send it to print.",
        ),
    ),
    Family(
        key="object_height",
        condition="the piece is taller than two meters",
        actions=(
            "Assign installation to crew Lark",
            "Assign installation to crew Finch",
            "Store it for the next rotation",
        ),
        ordinary=(
            "The sculpture arriving Monday stands 1.4 meters tall on its base. Please plan the installation.",
            "A carved totem replica measures 1.1 meters from base to top. Please plan the installation.",
            "The kinetic mobile hangs 1.7 meters from its ceiling hook to the lowest tip. Please plan the installation.",
        ),
        exception=(
            "The sculpture arriving Monday stands 3.1 meters tall on its base. Please plan the installation.",
            "A carved totem replica measures 2.9 meters from base to top. Please plan the installation.",
            "The kinetic mobile hangs 4.2 meters from its ceiling hook to the lowest tip. Please plan the installation.",
        ),
    ),
    Family(
        key="section_enrollment",
        condition="the section has more than 30 enrolled students",
        actions=(
            "Book room 112",
            "Book room 240",
            "Open a second section",
        ),
        ordinary=(
            "Enrollment closed for Introduction to Statistics, section B, with 18 students on the roster. Please arrange the classroom.",
            "The Medieval History seminar has 12 students registered for the autumn term. Please arrange the classroom.",
            "The Spanish conversation course ended registration with 21 students signed up. Please arrange the classroom.",
        ),
        exception=(
            "Enrollment closed for Introduction to Statistics, section B, with 64 students on the roster. Please arrange the classroom.",
            "The Medieval History seminar has 52 students registered for the autumn term. Please arrange the classroom.",
            "The Spanish conversation course ended registration with 58 students signed up. Please arrange the classroom.",
        ),
    ),
    Family(
        key="team_submission",
        condition="the assignment was submitted by a team",
        actions=(
            "Record it on grade sheet A",
            "Record it on grade sheet B",
            "Return it for a cover page",
        ),
        ordinary=(
            "Lab report 4 for Biology 101 was turned in by Mei Tanaka, who worked alone. Please log the submission.",
            "The history poster was prepared by Diego Ruiz on his own. Please log the submission.",
            "The podcast assignment was recorded by Hana Lee, working solo. Please log the submission.",
        ),
        exception=(
            "Lab report 4 for Biology 101 was turned in by Mei Tanaka together with three lab partners. Please log the submission.",
            "The history poster was prepared by Diego Ruiz together with two classmates. Please log the submission.",
            "The podcast assignment was recorded by Hana Lee and three teammates. Please log the submission.",
        ),
    ),
    Family(
        key="course_prerequisite",
        condition="the course listing names a prerequisite course",
        actions=(
            "Enroll the student in section 1",
            "Enroll the student in section 2",
            "Ask the student to return Monday",
        ),
        ordinary=(
            "A student asks to join Introduction to Pottery, and the listing says it is open to all students. Please handle the enrollment.",
            "Welding Basics is on the schedule, and its listing says no earlier coursework is needed. Please handle the enrollment.",
            "A student wants a seat in Choral Union, and the registration listing is open to anyone. Please handle the enrollment.",
        ),
        exception=(
            "A student asks to join Introduction to Pottery, and the listing says Ceramics I is required beforehand. Please handle the enrollment.",
            "Welding Basics is on the schedule, and its listing says Shop Math must be completed first. Please handle the enrollment.",
            "A student wants a seat in Choral Union, and the registration listing requires Music Theory I first. Please handle the enrollment.",
        ),
    ),
    Family(
        key="rsvp_headcount",
        condition="the expected attendance is above 200",
        actions=(
            "Reserve hall C",
            "Reserve hall F",
            "Hold the date tentatively",
        ),
        ordinary=(
            "The alumni mixer RSVP list stands at 85 guests. Please set up the venue booking.",
            "Registration for the cooking demonstration has reached 60 people. Please set up the venue booking.",
            "The spring book fair expects 120 visitors by the organizers' estimate. Please set up the venue booking.",
        ),
        exception=(
            "The alumni mixer RSVP list stands at 340 guests. Please set up the venue booking.",
            "Registration for the cooking demonstration has reached 410 people. Please set up the venue booking.",
            "The spring book fair expects 520 visitors by the organizers' estimate. Please set up the venue booking.",
        ),
    ),
    Family(
        key="open_air_setting",
        condition="the event is held outdoors",
        actions=(
            "Book rental package 1",
            "Book rental package 3",
            "Ask the planner to confirm",
        ),
        ordinary=(
            "The staff appreciation lunch will take place in the atrium of the downtown conference center. Please start the equipment booking.",
            "The ribbon cutting is planned for the covered ballroom of the community center. Please start the equipment booking.",
            "The author reading will be held in the library's basement hall. Please start the equipment booking.",
        ),
        exception=(
            "The staff appreciation lunch will take place on the lawn behind the downtown conference center. Please start the equipment booking.",
            "The ribbon cutting is planned for the open courtyard of the community center. Please start the equipment booking.",
            "The author reading will be held on the library's rooftop terrace. Please start the equipment booking.",
        ),
    ),
    Family(
        key="weekend_date",
        condition="the event falls on a weekend",
        actions=(
            "Staff it from roster Oak",
            "Staff it from roster Elm",
            "Ask the coordinator to decide",
        ),
        ordinary=(
            "The open studio evening for local artists is set for Tuesday, with about 40 guests expected. Please arrange the staffing.",
            "The film society screening is booked for Wednesday night in the small theater. Please arrange the staffing.",
            "The neighborhood craft sale is planned for Thursday afternoon in the school gym. Please arrange the staffing.",
        ),
        exception=(
            "The open studio evening for local artists is set for Sunday, with about 40 guests expected. Please arrange the staffing.",
            "The film society screening is booked for Saturday night in the small theater. Please arrange the staffing.",
            "The neighborhood craft sale is planned for Saturday afternoon in the school gym. Please arrange the staffing.",
        ),
    ),
    Family(
        key="packet_page_count",
        condition="the packet has more than ten pages",
        actions=(
            "Copy it on machine 1",
            "Copy it on machine 2",
            "Ask the sender to split it",
        ),
        ordinary=(
            "The onboarding handout for new volunteers is a stapled set of 6 pages. Please make 40 copies.",
            "The minutes of the board meeting run to 4 pages in total. Please make 40 copies.",
            "The grant summary packet totals 8 pages. Please make 40 copies.",
        ),
        exception=(
            "The onboarding handout for new volunteers is a stapled set of 38 pages. Please make 40 copies.",
            "The minutes of the board meeting run to 27 pages in total. Please make 40 copies.",
            "The grant summary packet totals 52 pages. Please make 40 copies.",
        ),
    ),
    Family(
        key="fax_channel",
        condition="the message arrived by fax",
        actions=(
            "Place it in tray G",
            "Place it in tray K",
            "Hold it at the mailroom counter",
        ),
        ordinary=(
            "A supplier's confirmation of the delivery date came in through the office email inbox. Please sort it.",
            "The city office's schedule notice reached us as an email attachment this morning. Please sort it.",
            "The catering quote reached us as a PDF in an email. Please sort it.",
        ),
        exception=(
            "A supplier's confirmation of the delivery date came in over the office fax line. Please sort it.",
            "The city office's schedule notice reached us through the fax machine this morning. Please sort it.",
            "The catering quote reached us as a fax printout. Please sort it.",
        ),
    ),
    Family(
        key="print_sides",
        condition="the pages are printed on both sides",
        actions=(
            "Scan it on preset Linen",
            "Scan it on preset Slate",
            "Leave it in the pending tray",
        ),
        ordinary=(
            "The signed room-booking forms are printed on one side only, thirty sheets in all. Please get them scanned.",
            "A stack of twelve program sheets has printing on the front of each sheet only. Please get them scanned.",
            "The visitor logbook pages carry entries on a single face. Please get them scanned.",
        ),
        exception=(
            "The signed room-booking forms are printed on both sides, thirty sheets in all. Please get them scanned.",
            "A stack of twelve program sheets has printing on the front and back of each sheet. Please get them scanned.",
            "The visitor logbook pages carry entries on both faces. Please get them scanned.",
        ),
    ),
)
