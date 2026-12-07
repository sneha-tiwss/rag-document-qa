"""Source text for the held-out evaluation PDFs (dataset v1.1.0).

These documents are independent of the v1.0.0 set in ``source_documents.py``:
new organisations, subjects and structures (an operations runbook, a data-heavy
public report, software release notes, a legal agreement and a Q&A page).
Every organisation, person, address, number, identifier and network address is
fictional; IP addresses are private-range, and contact details use reserved
example domains and fictional numbers.

The held-out set exists to check retrieval choices made on v1.0.0. It must not
be used to tune retrieval parameters. Edit the text here, never the PDFs, and
regenerate with ``python -m evaluation.generate_pdfs --dataset-version 1.1.0``.
Block rules are the same as in ``source_documents.py``.
"""

from evaluation.datasets.source_documents import SourceDocument


NETWORK_RUNBOOK = SourceDocument(
    filename="halvorsen_pier7_network_runbook.pdf",
    title="Halvorsen Freight Terminal - Network Operations Runbook",
    pages=(
        (
            "# Halvorsen Freight Terminal - Network Operations Runbook",
            "Document NOR-112, revision C, approved on 9 September 2026 by the Infrastructure "
            "Manager, Priya Okonkwo. This runbook covers the terminal's site network at Pier 7 "
            "and replaces revision B.",
            "# 1. Core addressing",
            "The management network uses VLAN 40 with the subnet 10.42.40.0/24. The default "
            "gateway for VLAN 40 is 10.42.40.1.",
            "The yard camera network uses VLAN 65 with the subnet 10.42.65.0/24. Cameras must "
            "never be placed on VLAN 40.",
            "The primary DNS resolver is 10.42.0.53 and the secondary DNS resolver is 10.42.0.54. "
            "Both resolvers forward external queries to the provider's resolvers.",
            "The crane telemetry collector, hostname tlm-coll-02, listens on UDP port 4739 for "
            "IPFIX flow records and on TCP port 8443 for its administration console.",
            "# 2. Remote access",
            "Engineers connect through the jump host jmp-pier7-01 at 10.42.40.20 using SSH on "
            "port 2222. Direct SSH to switches from outside VLAN 40 is blocked.",
            "Remote sessions time out after 15 minutes of inactivity. Vendor access accounts "
            "expire after 72 hours and must be re-requested through change control.",
            "# 3. Change control",
            "Every change needs a change record in the CR-YYYY-NNNN format, for example "
            "CR-2026-0418. Standard changes are pre-approved; normal changes need approval from "
            "the Change Advisory Board, which meets every Tuesday at 10:00.",
            "Emergency changes may be made by the on-call engineer but must be recorded within "
            "24 hours of the change.",
        ),
        (
            "# 4. Alert codes",
            "ALR-310 means a core switch power supply has failed; the switch keeps running on the "
            "second supply. Open a priority 2 ticket and replace the supply within 5 working days.",
            "ALR-311 means both power supplies of a core switch have failed. Treat ALR-311 as "
            "priority 1 and page the on-call engineer immediately.",
            "ALR-520 means the uplink to the port authority network is down. Traffic fails over "
            "to the LTE backup router, rtr-lte-01, which is limited to 50 Mbit/s.",
            "ALR-745 indicates that a gate reader's certificate expires in less than 14 days. "
            "Renew the certificate from the internal certificate authority, ca.halvorsen.internal.",
            "# 5. Backups and maintenance",
            "Switch configurations are backed up nightly at 02:30 to the archive server "
            "bak-cfg-01. Backups are retained for 90 days.",
            "The monthly maintenance window is the first Sunday of each month from 01:00 to "
            "05:00. Firmware upgrades outside this window need a normal change.",
            "# 6. Escalation contacts",
            "The network on-call rota is managed in the PagerHub tool under the service name "
            "PIER7-NET. If the on-call engineer does not acknowledge a page within 10 minutes, "
            "the page escalates to the Infrastructure Manager.",
        ),
        (
            "# 7. Wireless network",
            "The terminal Wi-Fi uses two SSIDs. HFT-OPS is for company devices and authenticates "
            "with 802.1X against the RADIUS servers at 10.42.0.61 and 10.42.0.62 on UDP port 1812. "
            "HFT-GUEST is for visitors, is isolated from all internal VLANs and is limited to 10 "
            "Mbit/s per device.",
            "Handheld scanners use the HFT-SCAN SSID on VLAN 72 with the subnet 10.42.72.0/23. "
            "Scanners roam between 38 access points across the yard; an access point that loses its "
            "controller connection keeps serving clients for up to 30 minutes.",
            "# 8. Time and logging",
            "All network devices synchronise time from the NTP servers ntp1.halvorsen.internal and "
            "ntp2.halvorsen.internal on UDP port 123. A clock offset of more than 500 milliseconds "
            "raises alert ALR-610.",
            "Syslog messages are sent to the log collector log-pier7-01 at 10.42.40.30 on TCP port "
            "6514 using TLS. Logs are kept for 400 days to meet the port authority's audit "
            "requirements.",
            "# 9. Firewall rules",
            "The perimeter firewall fw-pier7-a allows inbound traffic only from the port authority "
            "network 172.20.8.0/22 and only to the EDI gateway at 10.42.50.15 on TCP port 5022. All "
            "other inbound traffic is dropped and logged.",
            "Outbound internet access from the yard camera network is blocked. Camera firmware "
            "updates are staged on the internal update server upd-cam-01 and pulled by the cameras "
            "on TCP port 8080.",
        ),
        (
            "# 10. Power and environment",
            "Each network cabinet has an uninterruptible power supply sized for 45 minutes at full "
            "load. The main equipment room at Building 3 is cooled by two air conditioning units; a "
            "room temperature above 30 degrees Celsius raises alert ALR-820.",
            "Generator power for Building 3 starts automatically within 12 seconds of a mains "
            "failure and is tested on the last Friday of each month.",
            "# 11. Spare parts",
            "The spares cabinet in Building 3 holds two spare core switch power supplies, four access "
            "points, one spare firewall and a set of optical transceivers. Spares are counted every "
            "quarter, and any item used must be logged in the asset register within one working day.",
            "# 12. Document history",
            "Revision A was issued in March 2024 for the opening of Pier 7. Revision B, issued in "
            "February 2025, added the yard camera network. Revision C adds the alert code table, the "
            "wireless network section and the firewall rules.",
        ),
    ),
)


WATER_QUALITY_REPORT = SourceDocument(
    filename="orrin_valley_water_quality_2025.pdf",
    title="Orrin Valley Water Authority - 2025 Annual Water Quality Report",
    pages=(
        (
            "# Orrin Valley Water Authority - 2025 Annual Water Quality Report",
            "This report covers drinking water supplied between 1 January 2025 and 31 December "
            "2025 to 48,300 households in the Orrin Valley service area. It was published on "
            "28 March 2026.",
            "# Where your water comes from",
            "About 70 percent of our water comes from the Tallis Reservoir and the remaining 30 "
            "percent from three groundwater wells at Brenning Farm. Reservoir water is treated at "
            "the Hollin Ridge treatment works, which can process up to 62 million litres per day.",
            "# Testing in 2025",
            "We collected 6,214 samples during 2025 from 112 sampling points, including customer "
            "taps, service reservoirs and the treatment works outlet. Samples were analysed by "
            "Calder Environmental Laboratories, which is accredited under ISO/IEC 17025.",
            "# Results summary (selected parameters)",
            "Nitrate: average 18.2 mg/l, highest 31.5 mg/l, regulatory limit 50 mg/l.",
            "Lead: average 1.1 micrograms per litre, highest 6.8 micrograms per litre, regulatory "
            "limit 10 micrograms per litre.",
            "Turbidity at the treatment works outlet: average 0.12 NTU, highest 0.41 NTU, "
            "operational target below 1.0 NTU.",
            "Free chlorine at customer taps: average 0.38 mg/l, range 0.05 to 0.92 mg/l.",
            "Fluoride: average 0.21 mg/l. Fluoride is not added to the Orrin Valley supply.",
        ),
        (
            "# Exceedances and incidents",
            "Two samples did not meet the standard in 2025. On 14 July 2025 a sample from a "
            "customer tap on Quarry Lane contained coliform bacteria; a repeat sample taken on "
            "16 July 2025 was clear, and the cause was traced to the household's kitchen tap.",
            "On 3 November 2025, a sample at the Brenning Farm wells showed manganese at 72 "
            "micrograms per litre, above the limit of 50 micrograms per litre. Well 2 was taken "
            "out of service the same day and returned to service on 21 November 2025 after its "
            "filter media were replaced.",
            "# Water hardness",
            "Our water is moderately hard. Average hardness was 164 mg/l as calcium carbonate. "
            "Customers supplied mainly from the Brenning Farm wells receive harder water, around "
            "240 mg/l.",
            "# Investment plans",
            "In 2026 we will replace 9.5 kilometres of lead and iron mains in the Ashby and "
            "Quarry Lane districts, at an estimated cost of 4.2 million pounds. A new ultraviolet "
            "treatment stage at Hollin Ridge is planned to start operating in spring 2027.",
            "# Contact us",
            "Questions about this report can be sent to the Water Quality Team at "
            "quality@orrinvalleywater.example or by phone on 0800 555 0172, Monday to Friday from "
            "08:00 to 18:00.",
        ),
        (
            "# Treatment process at Hollin Ridge",
            "Water from the Tallis Reservoir passes through coagulation, settlement, rapid gravity "
            "filtration and slow sand filtration before chlorination. Treated water is held in two "
            "clear-water tanks with a combined capacity of 18 million litres before it enters the "
            "distribution network.",
            "Groundwater from the Brenning Farm wells needs less treatment: it is filtered to remove "
            "iron and manganese and then chlorinated at the Brenning Farm pumping station.",
            "# Service reservoirs",
            "Treated water is stored in seven service reservoirs before it reaches customers. The "
            "largest, Kellow Hill reservoir, holds 9 million litres; the smallest, Pennock Top, holds "
            "0.8 million litres. Each reservoir is inspected inside every ten years and its outlet is "
            "sampled every week.",
            "# Taste and appearance",
            "In 2025 we received 286 contacts about taste, odour or appearance, down from 341 in "
            "2024. Most reports of discoloured water followed mains repairs in the Ashby district in "
            "February and March.",
            "Water can occasionally taste of chlorine after maintenance. Keeping a jug of tap water "
            "in the fridge for a few hours usually removes the taste.",
        ),
        (
            "# Lead pipes in your home",
            "The authority owns the pipes up to the property boundary; pipes inside the boundary "
            "belong to the property owner. Homes built before 1970 may still have lead supply pipes. "
            "Customers who replace their own lead supply pipe can apply for a grant of up to 400 "
            "pounds.",
            "If you think you have lead pipes, run the cold tap for two minutes before using water "
            "for drinking or cooking when it has not been used for several hours, such as first "
            "thing in the morning.",
            "# Priority services",
            "Customers who rely on water for medical reasons can join the Priority Services "
            "Register. During a supply interruption, registered customers receive bottled water "
            "deliveries within 6 hours.",
            "# Glossary",
            "mg/l: milligrams per litre. NTU: nephelometric turbidity units, a measure of "
            "cloudiness. Coliform bacteria: a group of bacteria used as an indicator of possible "
            "contamination.",
        ),
    ),
)


RELEASE_NOTES = SourceDocument(
    filename="kestrel_field_app_release_notes.pdf",
    title="Kestrel Field App - Release Notes, versions 3.4 to 3.6",
    pages=(
        (
            "# Kestrel Field App - Release Notes, versions 3.4 to 3.6",
            "These notes list changes to the Kestrel Field App for Android and iOS. Ticket "
            "numbers refer to the KST issue tracker.",
            "# Version 3.6.0 (released 2 October 2026)",
            "New: offline map packs can be downloaded per region from Settings > Maps. Each pack "
            "is limited to 1.5 GB (KST-2210).",
            "Changed: the minimum supported Android version is now Android 10 (API level 29). "
            "Devices on Android 9 keep working with version 3.5.2 but receive no further updates.",
            "Fixed: photos attached to a job were sometimes uploaded twice on slow connections "
            "(KST-2187).",
            'Fixed: error E-1043 "Token refresh failed" appeared after the device clock changed '
            "for daylight saving time (KST-2195).",
            "# Version 3.5.2 (released 11 August 2026)",
            "Fixed: the barcode scanner could not read Code 128 labels printed at less than 20 mm "
            "wide (KST-2142).",
            "Security: the app now pins the certificate of api.kestrelfield.example, and requests "
            "to any other host for job data are refused (KST-2150).",
            "# Version 3.5.0 (released 30 June 2026)",
            "New: job checklists support mandatory photo steps. A job cannot be closed until every "
            "mandatory photo step has a photo (KST-2071).",
            "Deprecated: the v1 sync endpoint /api/v1/sync is deprecated and will be removed in "
            "version 3.8. Integrations must move to /api/v2/jobs/sync.",
        ),
        (
            "# Version 3.4.1 (released 19 May 2026)",
            'Fixed: error E-2201 "Storage quota exceeded" was shown even when more than 500 MB '
            "was free, because cached map tiles were counted twice (KST-1988).",
            "Fixed: the signature pad did not respond on tablets wider than 1280 pixels in "
            "landscape mode (KST-1994).",
            "# Version 3.4.0 (released 7 April 2026)",
            "New: dark mode follows the device setting by default and can be overridden under "
            "Settings > Display.",
            "Changed: background location updates now run every 5 minutes instead of every 2 "
            "minutes while a job is in progress, to reduce battery use (KST-1950).",
            "# Known issues",
            "KST-2231: on iOS 18.1, push notifications may arrive up to 10 minutes late when Low "
            "Power Mode is on. A fix is planned for version 3.6.1.",
            "KST-2240: exporting a job report to PDF fails with error E-3307 if the report "
            "contains more than 200 photos. As a workaround, export the photos separately.",
            "# Error code reference",
            "E-1043: token refresh failed; sign out and sign in again if it persists. "
            "E-2201: local storage is full. E-3307: the PDF export exceeded its size limit. "
            "E-4100: the server rejected the request because the app version is too old.",
        ),
        (
            "# Version 3.3.2 (released 24 February 2026)",
            "Fixed: job notes longer than 4,000 characters were cut off when synced (KST-1902).",
            "Fixed: the app crashed with error E-5012 when a job had no assigned customer address "
            "(KST-1911).",
            "# Version 3.3.0 (released 13 January 2026)",
            "New: technicians can scan a QR code on a customer's meter to open the matching asset "
            "record (KST-1840).",
            "Changed: the session timeout for signed-in users was reduced from 24 hours to 12 hours, "
            "as required by the customer security review (KST-1856).",
            "Removed: the legacy CSV export was removed. Use the job report export in PDF or XLSX "
            "format instead.",
            "# Supported platforms",
            "Android: Android 10 or later from version 3.6.0. iOS: iOS 16 or later. Tablets with "
            "screens of 8 inches or larger are supported in landscape and portrait mode. The app is "
            "not supported on rooted or jailbroken devices.",
        ),
        (
            "# Configuration keys for administrators",
            "Administrators can set these keys in the Kestrel admin console under Organisation > "
            "Mobile settings.",
            "sync.interval.minutes sets how often the app syncs jobs in the background. The default "
            "is 15 and the allowed range is 5 to 60.",
            "photo.max.megapixels limits the resolution of attached photos. The default is 8; larger "
            "photos are downscaled before upload.",
            "offline.retention.days sets how long completed jobs stay on the device after they are "
            "synced. The default is 7 days.",
            "# Getting help",
            "Report problems from the app under Help > Send diagnostics, which attaches the device "
            "log and the app version. For urgent issues, the support desk is reachable at "
            "support@kestrelfield.example.",
        ),
    ),
)


COMMERCIAL_LEASE = SourceDocument(
    filename="marlowe_court_unit4b_lease.pdf",
    title="Commercial Lease Agreement - Unit 4B, Marlowe Court",
    pages=(
        (
            "# Commercial Lease Agreement - Unit 4B, Marlowe Court",
            "This lease is made on 5 January 2026 between Marlowe Court Properties Ltd (the "
            "Landlord) and Tamsin & Reed Bakery Ltd (the Tenant) for Unit 4B, Marlowe Court, "
            "18 Canal Street, Dunmere.",
            "# 1. Definitions",
            '"Commencement Date" means 1 February 2026. "Term" means five years starting on the '
            'Commencement Date. "Permitted Use" means a bakery and cafe with seating for no more '
            "than 40 customers.",
            '"Business Day" means any day other than a Saturday, a Sunday or a public holiday in '
            "Dunmere.",
            "# 2. Rent",
            "The annual rent is 38,400 pounds, payable in equal monthly instalments of 3,200 "
            "pounds in advance on the first Business Day of each month.",
            "The Tenant will not pay rent for the first three months of the Term (the Rent-Free "
            "Period). The first rent payment is due on 1 May 2026.",
            "# 3. Rent review",
            "The rent will be reviewed on the third anniversary of the Commencement Date. The "
            "reviewed rent will be the current market rent, but it will not be less than the rent "
            "payable immediately before the review.",
            "# 4. Deposit",
            "On signing, the Tenant will pay a deposit of 9,600 pounds, equal to three months' "
            "rent. The Landlord will hold the deposit in a separate account and return it within "
            "30 days after the end of the Term, less any amounts owed.",
        ),
        (
            "# 5. Repairs and alterations",
            "The Tenant is responsible for internal repairs and decoration. The Landlord is "
            "responsible for the roof, the external walls and the structure of the building.",
            "The Tenant must not make structural alterations. Non-structural alterations need the "
            "Landlord's written consent, which will not be unreasonably withheld; the Landlord "
            "must respond to a request within 15 Business Days.",
            "# 6. Insurance",
            "The Landlord will insure the building against fire, flood and storm damage and will "
            "recover the premium from the Tenant as a service charge. The Tenant must insure its "
            "own fixtures, stock and equipment and hold public liability cover of at least 5 "
            "million pounds.",
            "# 7. Break clause",
            "The Tenant may end this lease on 31 January 2029 by giving the Landlord at least six "
            "months' written notice, provided that all rent due has been paid. No break right is "
            "given to the Landlord.",
            "# 8. Notices",
            "Notices must be in writing and delivered by hand or by recorded post to the addresses "
            "above. A notice sent by recorded post is treated as received on the second Business "
            "Day after posting. Notices sent by email are not valid.",
            "# 9. Governing law",
            "This lease is governed by the law of England and Wales.",
        ),
        (
            "# 10. Use of the premises",
            "The Tenant must use the premises only for the Permitted Use. The Tenant may trade "
            "between 06:00 and 22:00 every day. Trading outside these hours needs the Landlord's "
            "written consent.",
            "The Tenant must not play amplified music that can be heard outside the premises, and "
            "must keep the extraction system serviced at least every six months by a qualified "
            "engineer.",
            "# 11. Signage",
            "The Tenant may display one fascia sign above the shop front and one projecting sign, in "
            "each case of a design approved by the Landlord. Illuminated signs must be switched off "
            "between 23:00 and 06:00.",
            "# 12. Assignment",
            "The Tenant may assign the whole of this lease with the Landlord's written consent, "
            "which will not be unreasonably withheld. As a condition of consent, the outgoing Tenant "
            "must guarantee the new tenant's obligations under an authorised guarantee agreement.",
            "# 13. Landlord's access",
            "The Landlord may enter the premises to inspect them or carry out repairs after giving "
            "the Tenant at least 48 hours' notice, except in an emergency, when no notice is "
            "required.",
        ),
        (
            "# 14. Default and forfeiture",
            "If any rent is unpaid for 21 days after it is due, the Landlord may charge interest at "
            "4 percent above the Bank of England base rate from the due date until payment.",
            "If rent remains unpaid for 60 days, or the Tenant seriously breaches this lease and "
            "does not remedy the breach within 30 days of a written warning, the Landlord may end "
            "this lease by re-entering the premises.",
            "# 15. End of the Term",
            "At the end of the Term the Tenant must return the premises in good repair and remove "
            "its fixtures and signs, making good any damage caused by their removal. The Landlord's "
            "surveyor will carry out a final inspection within 10 Business Days.",
            "# Signatures",
            "Signed for Marlowe Court Properties Ltd by Harriet Vance, Director. Signed for Tamsin & "
            "Reed Bakery Ltd by Owen Reed, Director. Witnessed by Leona Ash, solicitor, of Ash Patel "
            "LLP.",
        ),
    ),
)


GARDEN_FAQ = SourceDocument(
    filename="fenwick_botanical_garden_faq.pdf",
    title="Fenwick Botanical Garden - Visitor Questions and Answers",
    pages=(
        (
            "# Fenwick Botanical Garden - Visitor Questions and Answers",
            "Updated 1 October 2026. Fenwick Botanical Garden is at 2 Ellery Road, Hatchford. "
            "All prices include tax.",
            "# When are you open?",
            "From April to September the garden is open daily from 09:00 to 19:00. From October "
            "to March it is open from 09:30 to 16:30. Last entry is one hour before closing. The "
            "garden is closed on 25 and 26 December.",
            "# How much are tickets?",
            "Adult tickets cost 14 pounds and concession tickets cost 11 pounds. Children under 5 "
            "enter free, and children aged 5 to 15 pay 6 pounds. A family ticket for two adults "
            "and up to three children costs 36 pounds.",
            "# Can I bring my dog?",
            "Only assistance dogs are allowed in the garden. Other dogs can stay in the shaded "
            "kennels by the Ellery Road gate, which are free to use and available on a first "
            "come, first served basis.",
            "# Is there parking?",
            "The car park has 160 spaces, including 12 accessible spaces near the main gate. "
            "Parking costs 3 pounds for up to four hours and 5 pounds for the whole day. Members "
            "park free.",
            "# How do I become a member?",
            "Individual membership costs 52 pounds a year and joint membership for two adults at "
            "the same address costs 85 pounds. Members get free entry, free parking and 10 "
            "percent off in the shop.",
        ),
        (
            "# Can I visit the glasshouses?",
            "The Palm House and the Alpine House are included in the ticket. The Orchid Vault "
            "opens only on Saturdays from 11:00 to 15:00, with a maximum of 20 visitors at a "
            "time, and needs a timed slot booked on the day at the Visitor Centre.",
            "# Is the garden accessible?",
            "Most paths are step-free. The Rock Garden has steps and gravel and is not suitable "
            "for wheelchairs. Two manual wheelchairs and one mobility scooter can be borrowed "
            "free of charge from the Visitor Centre; the scooter must be booked at least 48 "
            "hours in advance.",
            "# Can I take photographs?",
            "Personal photography is welcome. Commercial photography, filming and wedding shoots "
            "need a photography permit, which costs 120 pounds per half day and must be "
            "requested at least 10 working days in advance.",
            "# What should I do if I lose something?",
            "Lost property is kept at the Visitor Centre for 30 days. Call 01632 960 418 to ask "
            "about a lost item.",
        ),
        (
            "# Can I have a picnic?",
            "Picnics are welcome on the Great Lawn and in the Orchard. Barbecues, open fires and "
            "glass bottles are not allowed anywhere in the garden.",
            "# Do you run guided tours?",
            "Free guided tours leave from the Visitor Centre at 11:30 and 14:00 on Wednesdays and "
            "Sundays and last about 75 minutes. Private group tours for 10 to 25 people cost 8 "
            "pounds per person and must be booked two weeks ahead.",
            "# Can school groups visit?",
            "School groups visit free of charge from Monday to Friday during term time if booked at "
            "least three weeks in advance. One adult is required for every eight pupils, and adults "
            "accompanying the group also enter free.",
            "# Are there events at the garden?",
            "The Spring Plant Fair takes place on the first weekend of May, and the Lantern Walk runs "
            "on Friday and Saturday evenings in December. Lantern Walk tickets are sold separately "
            "and are not included in membership.",
        ),
        (
            "# Can I buy plants?",
            "The plant shop next to the Visitor Centre sells plants propagated in our nurseries. It "
            "opens at the same time as the garden and closes 30 minutes before the garden closes.",
            "# Can I volunteer?",
            "Volunteers help in the nurseries, at the Visitor Centre and as tour guides. Volunteers "
            "must be at least 16 years old and commit to one half day a week for at least six "
            "months. Apply through the volunteering page of our website.",
            "# What happens in bad weather?",
            "The garden may close at short notice when winds above 50 miles per hour are forecast, "
            "because of the risk from falling branches. Closures are announced on our website by "
            "08:00 on the day, and tickets for a closed day are refunded in full.",
            "# Who runs the garden?",
            "Fenwick Botanical Garden is run by the Fenwick Garden Trust, a registered charity "
            "founded in 1962. Ticket income pays for about 60 percent of the garden's running costs.",
        ),
    ),
)


HELDOUT_SOURCE_DOCUMENTS: tuple[SourceDocument, ...] = (
    NETWORK_RUNBOOK,
    WATER_QUALITY_REPORT,
    RELEASE_NOTES,
    COMMERCIAL_LEASE,
    GARDEN_FAQ,
)
