"""Version-controlled source text for the synthetic evaluation PDFs.

Every organisation, person, product, address and figure below is fictional and
was written for this evaluation set. ``evaluation/generate_pdfs.py`` turns these
definitions into the PDFs in ``evaluation/datasets/documents/``; edit the text
here, never the PDFs, and regenerate.

Each page is a list of blocks. A block that starts with ``# `` is rendered as a
heading; every other block is a paragraph. Facts that the evaluation dataset
quotes as evidence must appear verbatim, on one page, in a single block.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceDocument:
    """One synthetic document: an output filename, a title and its pages."""

    filename: str
    title: str
    pages: tuple[tuple[str, ...], ...]


TRAVEL_POLICY = SourceDocument(
    filename="corvane_travel_expense_policy.pdf",
    title="Corvane Analytics - Travel and Expense Policy",
    pages=(
        (
            "# Corvane Analytics - Travel and Expense Policy",
            "Policy number FIN-07, version 4.2. This version is effective from 1 March 2026 "
            "and replaces version 4.1, which was issued on 15 January 2025. The policy is "
            "owned by the Finance Operations team and is reviewed every twelve months.",
            "# 1. Purpose and scope",
            "This policy explains how employees of Corvane Analytics plan, approve, book and "
            "claim business travel and related expenses. It applies to all permanent "
            "employees, fixed-term employees and contractors who travel on company business. "
            "Travel for client projects that is billed back to a client follows this policy "
            "unless the client contract sets stricter limits, in which case the client limits "
            "apply. Relocation expenses are covered by the separate Relocation Policy FIN-11 "
            "and are not described here.",
            "# 2. Approval before travel",
            "Every business trip must be approved in the TravelDesk tool before any booking is "
            "made. Domestic trips with an estimated total cost of up to 2,000 USD require "
            "approval from the traveller's line manager. Domestic trips with an estimated "
            "total cost above 2,000 USD require approval from the department director.",
            "All international trips require approval from the Chief Financial Officer, "
            "regardless of cost. International approval requests must be submitted at least "
            "21 days before departure so that visa and insurance checks can be completed.",
            "Approvals are valid for 60 days. If the trip has not started within 60 days of "
            "approval, a new request must be submitted. Changes that increase the estimated "
            "cost by more than 15 percent also require a new approval.",
            "# 3. Booking flights and trains",
            "Flights must be booked through TravelDesk at least 14 days before departure, "
            "unless the trip is urgent and the approver confirms the urgency in writing. "
            "Economy class is required for flights shorter than 6 hours. Premium economy "
            "may be booked for flights of 6 hours or longer. Business class is not "
            "permitted except when an occupational health assessment requires it.",
            "Rail travel is preferred over flying for journeys of under 4 hours door to door. "
            "Standard class rail tickets are the default; first class rail is allowed only "
            "when it costs no more than standard class or when travelling overnight.",
        ),
        (
            "# 4. Accommodation",
            "Hotels must be booked through TravelDesk wherever possible so that the company "
            "can locate travellers in an emergency. The nightly room rate, excluding taxes, "
            "must not exceed 180 USD per night in standard cities. In high-cost cities the "
            "limit is 260 USD per night. The high-cost cities are London, New York, Tokyo, "
            "Zurich and Singapore.",
            "Employees attending a conference may stay at the official conference hotel even "
            "if its rate is above the limit, provided the rate is the published conference "
            "rate. Room upgrades, minibar charges and in-room entertainment are paid by the "
            "employee. Stays with friends or family are allowed, but no accommodation "
            "allowance is paid for them.",
            "# 5. Daily meal allowance (per diem)",
            "Meals are covered by a fixed daily allowance instead of itemised receipts. The "
            "domestic per diem is 65 USD per day. The international per diem is 95 USD per "
            "day. On the first and last day of a trip, 75 percent of the daily rate is paid.",
            "When a meal is provided free of charge, for example by a client or at a "
            "conference, the allowance is reduced: breakfast reduces it by 15 percent, lunch "
            "by 30 percent and dinner by 40 percent. Team dinners hosted by a manager are "
            "claimed by the manager as business entertainment and do not count towards the "
            "per diem.",
            "# 6. Ground transport and mileage",
            "Public transport, airport shuttles and standard taxis or ride-hailing services "
            "are reimbursed at cost with a receipt. Car hire must be approved in advance and "
            "limited to compact or intermediate cars, unless four or more employees travel "
            "together.",
            "Employees who use their own car for business journeys are reimbursed at 0.62 USD "
            "per mile. Commuting between home and the employee's usual office is not "
            "reimbursable. Parking and road tolls on business journeys are reimbursed with "
            "a receipt; parking fines and speeding fines are never reimbursed.",
            "# 7. Business entertainment",
            "Client entertainment is limited to 120 USD per person, including the employee, "
            "and must be pre-approved by the department director when the total bill is "
            "expected to exceed 600 USD. The names and companies of all guests must be "
            "recorded on the expense claim.",
        ),
        (
            "# 8. Submitting expense claims",
            "Expense claims must be submitted in the ExpensePoint system within 30 days of "
            "the end of the trip. Claims submitted between 31 and 90 days after the trip "
            "require a written explanation and director approval. Claims submitted more "
            "than 90 days after the trip are rejected and will not be reimbursed.",
            "An itemised receipt is required for every expense over 25 USD. Expenses of 25 "
            "USD or less may be claimed without a receipt, up to a total of 100 USD per "
            "trip. A photograph of a paper receipt uploaded to ExpensePoint is accepted as "
            "the original; paper receipts do not need to be posted to Finance.",
            "# 9. Reimbursement",
            "Approved claims are reimbursed within 10 business days of final approval. "
            "Payments are made by bank transfer together with the next payroll run. Claims "
            "in foreign currencies are converted at the exchange rate on the date of the "
            "expense, as shown on the card statement or the receipt.",
            "# 10. Corporate cards",
            "Employees who travel more than four times a year are issued a corporate card. "
            "The corporate card has a monthly limit of 5,000 USD. It must not be used for "
            "personal purchases, even if the employee intends to repay them. Cash "
            "withdrawals are limited to 300 USD per trip and must be justified on the "
            "expense claim.",
            "# 11. Non-reimbursable items",
            "The following items are never reimbursed: alcohol outside approved client "
            "entertainment, personal travel insurance, airline lounge memberships, seat or "
            "cabin upgrades, laundry on trips shorter than five nights, traffic or parking "
            "fines, and expenses for travelling companions.",
            "# 12. Contacts and exceptions",
            "Questions about this policy should be sent to the Finance Operations team at "
            "expenses@corvane.example. Exceptions to this policy must be requested in "
            "writing and approved by the Chief Financial Officer before the expense is "
            "incurred. Misuse of company funds is handled under the Disciplinary Policy "
            "HR-03.",
        ),
    ),
)


GATEWAY_GUIDE = SourceDocument(
    filename="lumen_lg400_gateway_guide.pdf",
    title="Lumen LG-400 Sensor Gateway - Technical Guide",
    pages=(
        (
            "# Lumen LG-400 Sensor Gateway - Technical Guide",
            "Document LG400-TG, revision C, for firmware 3.1. Published by Lumen Field "
            "Systems, a fictional industrial monitoring company. This guide covers hardware, "
            "installation, configuration, firmware updates and troubleshooting.",
            "# 1. Product overview",
            "The LG-400 is an edge gateway that collects readings from industrial sensors, "
            "buffers them locally and forwards them to the Lumen Cloud platform or to a "
            "customer's own broker. A single LG-400 supports up to 128 connected sensors. "
            "Supported field and uplink protocols are Modbus TCP, MQTT 5.0 and OPC UA.",
            "# 2. Hardware specifications",
            "Processor: quad-core ARM Cortex-A53 running at 1.4 GHz. Memory: 2 GB of RAM. "
            "Storage: 16 GB eMMC, of which 4 GB is reserved for the offline data buffer.",
            "Network interfaces: two Gigabit Ethernet ports, one RS-485 serial port and an "
            "optional LTE Cat-M1 modem. The LTE modem is sold separately as accessory "
            "LG-LTE1.",
            "Power: 12 to 24 V DC input, with a typical power draw of 6.5 W and a maximum of "
            "11 W when the LTE modem is transmitting. The gateway operates at temperatures "
            "from -20 C to 60 C and is rated IP54 for dust and splash resistance when the "
            "port covers are fitted.",
            "Dimensions: 160 x 110 x 42 mm. Weight: 620 g. The enclosure is mounted on a "
            "standard 35 mm DIN rail or on a wall bracket supplied in the box.",
            "# 3. Comparison with the previous model",
            "The LG-400 replaces the LG-300, which remains supported until 31 December 2027. "
            "The LG-300 supports a maximum of 64 sensors, buffers 24 hours of readings when "
            "offline and does not support OPC UA. The LG-300 uses a dual-core processor and "
            "1 GB of RAM. LG-300 configuration files can be imported into the LG-400 with the "
            "migration tool described in the Lumen Cloud documentation.",
        ),
        (
            "# 4. Installation and first login",
            "Mount the gateway, connect the power supply and connect a laptop to Ethernet "
            "port 1. The default management IP address is 192.168.50.1. The web management "
            "interface is served over HTTPS on port 8443. The default username is admin, "
            "and the one-time default password is printed on the label on the underside of "
            "the unit.",
            "At first login the administrator must set a new password. Passwords must be at "
            "least 12 characters long and contain at least one number and one symbol. After "
            "five failed login attempts the account is locked for 15 minutes.",
            "# 5. Sensor configuration",
            "Sensors are added on the Devices page by entering the sensor address, protocol "
            "and register map. The default polling interval is 30 seconds. The polling "
            "interval can be set from a minimum of 1 second to a maximum of 3600 seconds per "
            "sensor. Polling more than 64 sensors at a 1-second interval is not recommended "
            "because it can delay uplink traffic.",
            "Each reading is timestamped by the gateway using its internal clock, which is "
            "synchronised by NTP every 6 hours. If NTP is unreachable, readings are still "
            "recorded and flagged as unsynchronised.",
            "# 6. Offline buffering",
            "When the uplink is lost, the LG-400 keeps collecting readings and stores up to "
            "72 hours of readings in its offline buffer. When the connection is restored, "
            "buffered readings are sent in the order they were recorded, at up to 500 "
            "readings per second. If the buffer becomes full, the oldest readings are "
            "overwritten first.",
            "# 7. Security",
            "All management traffic is encrypted with TLS 1.3. MQTT connections support "
            "username and password authentication and mutual TLS with client certificates. "
            "Unused services can be disabled on the Security page. Remote SSH access is "
            "disabled by default and can only be enabled by an administrator for a maximum "
            "of 8 hours at a time.",
        ),
        (
            "# 8. Firmware updates",
            "Firmware images are signed by Lumen Field Systems, and the gateway refuses to "
            "install an image with an invalid signature. The LG-400 uses two firmware "
            "partitions, A and B. A new firmware image is written to the inactive partition, "
            "and the gateway restarts from it.",
            "If the gateway fails its health check within 10 minutes after an update, it "
            "automatically rolls back to the previous firmware partition. Updates can be "
            "installed from the web interface, from a USB drive or remotely from Lumen Cloud.",
            "# 9. Release notes for firmware 3.1",
            "Firmware 3.1 was released on 14 August 2026. It adds OPC UA client support, "
            "fixes an MQTT reconnection bug that could cause duplicate messages after a "
            "network outage, and raises the maximum number of sensors from 96 to 128. "
            "Firmware 3.0, released on 3 March 2026, introduced MQTT 5.0 support.",
            "# 10. Troubleshooting and status lights",
            "The STATUS light shows the gateway's state. Solid green means the gateway is "
            "running normally. Blinking amber means the gateway has no uplink connection and "
            "is buffering readings. Solid red indicates a hardware fault; contact support "
            "and do not power-cycle the unit repeatedly.",
            "To restart the gateway, press the reset button briefly. To restore factory "
            "settings, hold the reset button for 10 seconds until the STATUS light flashes "
            "blue. A factory reset erases all configuration and the offline buffer.",
            "# 11. Warranty and support",
            "The LG-400 has a 3-year limited hardware warranty from the date of purchase. "
            "Extended support contracts add next-business-day replacement. Technical support "
            "is available at support@lumenfield.example from 08:00 to 18:00 Central European "
            "Time, Monday to Friday.",
        ),
    ),
)


EMPLOYEE_HANDBOOK = SourceDocument(
    filename="brightwater_employee_handbook.pdf",
    title="Brightwater Logistics - Employee Handbook 2026",
    pages=(
        (
            "# Brightwater Logistics - Employee Handbook 2026",
            "This handbook applies to all office-based and remote employees of Brightwater "
            "Logistics, a fictional freight and warehousing company. Warehouse operatives "
            "are covered by the separate Site Operations Handbook. The handbook is maintained "
            "by the People Team and was last updated on 6 January 2026.",
            "# 1. Working hours",
            "The standard working week is 37.5 hours. Brightwater uses flexible working "
            "hours with core hours from 10:00 to 15:00, Monday to Friday. Outside core hours, "
            "employees may choose when they start and finish, provided they agree their "
            "pattern with their manager and attend scheduled meetings.",
            "# 2. Hybrid working",
            "Office-based employees work in the office for a minimum of 2 days per week. "
            "Tuesday and Thursday are the company anchor days, when most team meetings and "
            "social events are scheduled. Employees with an approved fully remote contract "
            "are not required to attend the office but are expected to attend the annual "
            "company conference in person.",
            "Employees may work from another country for up to 20 working days in a calendar "
            "year, subject to manager approval and a tax and immigration check by the People "
            "Team at least 10 working days before travel.",
            "# 3. Probation and notice periods",
            "New employees complete a probation period of 6 months. During probation, the "
            "notice period for either side is 2 weeks. After probation is passed, the notice "
            "period is 4 weeks for employees and 8 weeks for managers at grade M2 and above.",
            "Probation reviews take place at 3 months and at 6 months. Probation may be "
            "extended once by up to 3 months if agreed objectives have not yet been met.",
        ),
        (
            "# 4. Annual leave",
            "Full-time employees receive 25 days of annual leave per year, plus public "
            "holidays. Employees gain one additional day of annual leave for each completed "
            "two years of service, up to a maximum of 30 days. The leave year runs from 1 "
            "January to 31 December.",
            "Up to 5 days of unused annual leave can be carried over into the next leave "
            "year. Carried-over days must be used by 31 March, after which they are lost. "
            "Leave requests of more than 10 consecutive working days must be submitted at "
            "least 6 weeks in advance.",
            "# 5. Sickness absence",
            "Employees who are unwell must tell their manager before 10:00 on the first day "
            "of absence. Employees may self-certify sickness for up to 7 calendar days. For "
            "absences longer than 7 calendar days, a doctor's note is required.",
            "Brightwater pays full salary during sickness absence for up to 10 weeks in any "
            "rolling 12-month period, and half salary for a further 10 weeks.",
            "# 6. Family leave",
            "The primary carer of a new child, whether by birth or adoption, receives 20 "
            "weeks of parental leave at full pay. The secondary carer receives 6 weeks of "
            "parental leave at full pay, which can be taken at any time in the first 12 "
            "months. Employees also receive up to 5 days of paid carer's leave per year to "
            "look after a dependant.",
            "# 7. Other leave",
            "Each employee may take 2 days of paid volunteering leave per year to support a "
            "registered charity. Bereavement leave of up to 5 paid days is granted on the "
            "death of a close family member. Jury service is paid in full.",
        ),
        (
            "# 8. Pension and benefits",
            "Brightwater matches employee pension contributions up to 6 percent of base "
            "salary. Employees are enrolled automatically after one month of employment and "
            "may opt out at any time. Private medical insurance is provided to all "
            "employees after probation, and family members can be added at the employee's "
            "own cost.",
            "# 9. Learning and development",
            "Each employee has a personal learning budget of GBP 1,500 per year for courses, "
            "certifications, books and conferences. Unused learning budget does not carry "
            "over to the next year. Employees who receive more than GBP 3,000 of funding for "
            "a single qualification must repay a share of it if they leave within 12 months "
            "of completing it.",
            "# 10. Equipment and home working",
            "Every employee receives a laptop, which is replaced every 3 years. Remote and "
            "hybrid employees can claim a one-time home office allowance of GBP 300 for "
            "furniture and equipment, which must be claimed within the first 6 months of "
            "employment.",
            "# 11. Gifts and conflicts of interest",
            "Gifts or hospitality from suppliers or customers worth more than GBP 50 must be "
            "declared to the Compliance team within 5 working days. Cash gifts must always be "
            "refused. Employees must declare any outside business interest that could "
            "conflict with their duties at Brightwater.",
            "# 12. Raising a grievance",
            "Employees should first raise a concern informally with their manager. If it is "
            "not resolved, a formal grievance can be submitted in writing to the People Team, "
            "who will arrange a meeting within 10 working days. Concerns about wrongdoing can "
            "also be reported anonymously through the SpeakUp line.",
        ),
    ),
)


ATLAS_STATUS_REPORT = SourceDocument(
    filename="project_atlas_status_report.pdf",
    title="Project Atlas - Q3 2026 Status Report",
    pages=(
        (
            "# Project Atlas - Q3 2026 Status Report",
            "Project Atlas replaces Brightwater Logistics' legacy warehouse management system "
            "with the CloudWMS platform in three warehouses. This report covers the period "
            "from 1 July 2026 to 30 September 2026 and was prepared for the steering "
            "committee. All names are fictional.",
            "# 1. Governance",
            "Project sponsor: Daniel Okafor, Chief Operations Officer. Project manager: Mei "
            "Lindqvist. Vendor lead: Tomas Ferreira of CloudWMS Ltd. The steering committee "
            "meets monthly, and its next meeting is scheduled for 21 October 2026.",
            "# 2. Executive summary",
            "Overall status is AMBER. Phase 1 is complete and the Phase 2 pilot is delivering "
            "better results than planned, but the go-live date has moved. The original "
            "go-live date of 1 November 2026 has been revised to 18 January 2027 because the "
            "vendor delivered the carrier integration API seven weeks late.",
            "# 3. Budget",
            "The approved budget for Project Atlas is GBP 2.4 million. Spending to the end of "
            "September 2026 is GBP 1.55 million, and the forecast cost at completion is GBP "
            "2.52 million. The forecast overrun is caused mainly by the extended contractor "
            "team during the delay. A change request for an additional GBP 120,000 will be "
            "presented at the next steering committee meeting.",
            "# 4. Related initiatives (outside Atlas scope)",
            "Project Beacon, the fleet telematics programme, has a separate approved budget "
            "of GBP 900,000 and is managed by Ravi Desai. Beacon plans to go live on 1 March "
            "2027 and shares no budget or staff with Atlas. The Glasgow warehouse roof "
            "replacement is also outside Atlas scope and is funded from the facilities "
            "budget.",
        ),
        (
            "# 5. Milestones",
            "Phase 1, data migration for the Leeds, Bristol and Glasgow warehouses, was "
            "completed on 15 July 2026. A total of 1.8 million product and location records "
            "were migrated with a validated error rate of 0.02 percent.",
            "Phase 2, the pilot at the Leeds warehouse, started on 2 September 2026 and will "
            "run until go-live. Phase 3, the rollout to the Bristol and Glasgow warehouses, "
            "will start after go-live. Bristol will go live first, followed by Glasgow four "
            "weeks later.",
            "# 6. Pilot results at Leeds",
            "During the first four weeks of the Leeds pilot, pick accuracy improved from 97.1 "
            "percent to 99.3 percent. Average order processing time fell from 42 minutes to "
            "28 minutes. Dock-to-stock time for inbound pallets fell from 5.5 hours to 3.9 "
            "hours.",
            "The pilot also found two issues. Barcode labels printed by one older supplier "
            "could not be scanned reliably, and the replenishment report ran slowly at the "
            "end of each shift. A fix for the replenishment report is included in the "
            "vendor's November release.",
            "# 7. Bristol and Glasgow readiness",
            "The Bristol warehouse has completed network upgrades and scanner installation. "
            "The Glasgow warehouse still needs 40 new handheld scanners, which are on order "
            "with an expected delivery date of 30 November 2026.",
        ),
        (
            "# 8. Risks",
            "R1 - Vendor delivery delay. Rating: high. Further delays to the CloudWMS carrier "
            "integration could push go-live beyond January 2027. Mitigation: weekly vendor "
            "checkpoints and a contractual penalty clause from 1 December 2026.",
            "R2 - Staff training. Rating: medium. A total of 140 warehouse staff need CloudWMS "
            "training before go-live, and 85 had been trained by 30 September 2026. "
            "Mitigation: two additional trainers have been hired for October and November.",
            "R3 - Peak season. Rating: medium. A peak-season change freeze applies from 15 "
            "November 2026 to 5 January 2027, during which no system changes may be deployed "
            "to the warehouses.",
            "# 9. Decisions",
            "Decision D-07: the legacy warehouse management system will run in parallel with "
            "CloudWMS for 4 weeks after go-live at each warehouse, in read-only mode after the "
            "first week. Decision D-08: Leeds pilot staff will act as super users and support "
            "the Bristol and Glasgow rollouts.",
            "# 10. Next steps",
            "Complete training for the remaining warehouse staff, approve the GBP 120,000 "
            "change request, finish user acceptance testing of the carrier integration by "
            "11 December 2026 and confirm the go-live readiness checklist at the January "
            "steering committee meeting.",
        ),
    ),
)


SOURCE_DOCUMENTS: tuple[SourceDocument, ...] = (
    TRAVEL_POLICY,
    GATEWAY_GUIDE,
    EMPLOYEE_HANDBOOK,
    ATLAS_STATUS_REPORT,
)
