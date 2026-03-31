import pandas as pd
import os

# Make sure the tests folder exists
os.makedirs("tests", exist_ok=True)

# The 100 Test Queries spanning all 5 Pillars of LexiGuard
data = [
    # --- POSH ACT (20 Queries) ---
    ("Can a male employee serve as the Presiding Officer of the Internal Complaints Committee?", "POSH Act 2013"),
    ("What is the maximum time limit for completing an inquiry into a sexual harassment complaint?", "POSH Act 2013"),
    ("Does the POSH Act apply to unorganized sectors and domestic workers?", "POSH Act 2013"),
    ("Is it mandatory to have an external NGO member on the ICC?", "POSH Act 2013"),
    ("What is the penalty for an employer who fails to constitute an Internal Complaints Committee?", "POSH Act 2013"),
    ("Can conciliation be used to settle a POSH complaint if the victim requests it?", "POSH Act 2013"),
    ("Can monetary settlement be the basis of a conciliation agreement under POSH?", "POSH Act 2013"),
    ("How many days does a woman have to file a complaint after an incident of sexual harassment?", "POSH Act 2013"),
    ("What happens if a malicious or false complaint is filed under the POSH Act?", "POSH Act 2013"),
    ("Are interns and visiting consultants covered under the definition of 'employee' in the POSH Act?", "POSH Act 2013"),
    ("What is the quorum required to conduct an ICC inquiry?", "POSH Act 2013"),
    ("Is the identity of the victim allowed to be published in the company newsletter?", "POSH Act 2013"),
    ("What action can be taken if the employer does not implement the ICC's recommendations?", "POSH Act 2013"),
    ("How long must the ICC hold office before a new committee is nominated?", "POSH Act 2013"),
    ("Can a complaint be filed by a legal heir if the aggrieved woman is physically unable to?", "POSH Act 2013"),
    ("Is the employer required to include POSH compliance details in the annual report?", "POSH Act 2013"),
    ("Does the Act cover harassment that occurs during business travel or company transport?", "POSH Act 2013"),
    ("Can a student file a POSH complaint against a professor?", "POSH Act 2013"),
    ("What is the appeal period for a party dissatisfied with the ICC's findings?", "POSH Act 2013"),
    ("Is the ICC granted the same powers as a civil court for summoning witnesses?", "POSH Act 2013"),

    # --- DPDP ACT (20 Queries) ---
    ("What is the maximum penalty amount for violating Section 9 regarding duties towards children?", "Dpdp Act 2023"),
    ("Is 'deemed consent' valid for processing personal data for marketing purposes?", "Dpdp Act 2023"),
    ("What are the specific obligations of a Significant Data Fiduciary?", "Dpdp Act 2023"),
    ("Can personal data be transferred to a foreign country that is blacklisted by the Central Government?", "Dpdp Act 2023"),
    ("Does the DPDP Act apply to personal data processed for personal or domestic purposes?", "Dpdp Act 2023"),
    ("What is the time limit for a Data Fiduciary to erase personal data after consent is withdrawn?", "Dpdp Act 2023"),
    ("Is it mandatory to appoint a Data Protection Officer (DPO) for all companies?", "Dpdp Act 2023"),
    ("What is the penalty for failing to notify the Data Protection Board of a data breach?", "Dpdp Act 2023"),
    ("Can a user withdraw their consent at any time under the DPDP Act?", "Dpdp Act 2023"),
    ("Are Data Fiduciaries required to conduct regular Data Protection Impact Assessments?", "Dpdp Act 2023"),
    ("Does the Act protect the data of deceased individuals?", "Dpdp Act 2023"),
    ("What constitutes 'legitimate use' for processing data without explicit consent?", "Dpdp Act 2023"),
    ("Can an employer process employee data without consent for attendance tracking?", "Dpdp Act 2023"),
    ("What is the fine for a Data Principal who registers a false grievance?", "Dpdp Act 2023"),
    ("Is the Data Protection Board a civil court?", "Dpdp Act 2023"),
    ("Does the DPDP Act cover non-digital (paper) records?", "Dpdp Act 2023"),
    ("Must the consent notice be provided only in English?", "Dpdp Act 2023"),
    ("Can tracking or behavioral monitoring of children be undertaken by a Data Fiduciary?", "Dpdp Act 2023"),
    ("What are the duties of a Consent Manager?", "Dpdp Act 2023"),
    ("Who has the authority to block public access to a Data Fiduciary's platform for repeated breaches?", "Dpdp Act 2023"),

    # --- COMPANIES ACT (20 Queries) ---
    ("What is the minimum quorum required for a Board Meeting under Section 174 of the Companies Act?", "Companies Act 2013"),
    ("Is it mandatory to spend 2% of average net profits on CSR activities?", "Companies Act 2013"),
    ("Can a public company provide a loan to its Director under Section 185?", "Companies Act 2013"),
    ("What is the maximum number of directors a private company can have without passing a special resolution?", "Companies Act 2013"),
    ("Is a resident director mandatory for all companies incorporated in India?", "Companies Act 2013"),
    ("How many days does a company have to file its annual return (MGT-7) after the AGM?", "Companies Act 2013"),
    ("Can a company issue shares at a discount under normal circumstances?", "Companies Act 2013"),
    ("What is the statutory limit on managerial remuneration in a public company?", "Companies Act 2013"),
    ("Does a One Person Company (OPC) need to hold an Annual General Meeting?", "Companies Act 2013"),
    ("What is the penalty for failing to distribute declared dividends within 30 days?", "Companies Act 2013"),
    ("Can the Board of Directors approve a merger without shareholder approval?", "Companies Act 2013"),
    ("Is it mandatory for a listed company to have a woman director?", "Companies Act 2013"),
    ("What is the time limit for issuing share certificates after incorporation?", "Companies Act 2013"),
    ("Can a company buy back its own shares if it has defaulted on deposit repayments?", "Companies Act 2013"),
    ("What is the minimum notice period required to call a Board Meeting?", "Companies Act 2013"),
    ("Under what conditions can a director be removed before the expiry of their term?", "Companies Act 2013"),
    ("Are companies required to rotate their statutory auditors?", "Companies Act 2013"),
    ("Can a company declare dividends out of capital?", "Companies Act 2013"),
    ("What is the maximum number of layers of subsidiaries a company can have?", "Companies Act 2013"),
    ("Does the Companies Act mandate the formation of an Audit Committee for all private companies?", "Companies Act 2013"),

    # --- CODE ON WAGES (20 Queries) ---
    ("If an employee resigns, what is the statutory time limit for paying their full and final settlement wages?", "Code on Wages 2019"),
    ("Can the company deduct 60% of an employee's salary to recover a loan?", "Code on Wages 2019"),
    ("Is there a gender wage gap allowed for same or similar work under the Code?", "Code on Wages 2019"),
    ("What is the minimum percentage of wages that must be paid as a bonus to eligible employees?", "Code on Wages 2019"),
    ("Can an employer deduct wages for an employee's absence from duty?", "Code on Wages 2019"),
    ("Does the Code on Wages apply to supervisory and managerial staff?", "Code on Wages 2019"),
    ("What is the national floor wage, and can state minimum wages be lower than it?", "Code on Wages 2019"),
    ("Are overtime wages calculated at twice the normal rate of wages?", "Code on Wages 2019"),
    ("Can an employer pay wages in kind instead of currency?", "Code on Wages 2019"),
    ("What is the penalty for paying less than the minimum wage?", "Code on Wages 2019"),
    ("How frequently must wages be paid to a daily wage worker?", "Code on Wages 2019"),
    ("Can fines imposed on an employee exceed 3% of their wages?", "Code on Wages 2019"),
    ("Is an employee dismissed for fraud eligible for an annual bonus?", "Code on Wages 2019"),
    ("What is the maximum wage period allowed under the Code?", "Code on Wages 2019"),
    ("Are employers required to maintain a register of wages for all employees?", "Code on Wages 2019"),
    ("Does the Code prohibit discrimination on the ground of sex in matters of recruitment?", "Code on Wages 2019"),
    ("Can an employer reduce wages to offset the cost of providing compliance amenities?", "Code on Wages 2019"),
    ("What happens if the date of wage payment falls on a public holiday?", "Code on Wages 2019"),
    ("Are transport allowances included in the definition of 'wages'?", "Code on Wages 2019"),
    ("Can an inspector initiate prosecution without giving the employer an opportunity to comply first?", "Code on Wages 2019"),

    # --- SEBI LODR / IT ACT (20 Queries) ---
    ("How soon must a listed entity disclose the outcome of a Board Meeting to the stock exchange under Regulation 30?", "SEBI LODR"),
    ("Is it mandatory for the Chairperson of a top 500 listed entity to be a non-executive director?", "SEBI LODR"),
    ("What is the minimum number of independent directors required if the Chairperson is a promoter?", "SEBI LODR"),
    ("Must a listed company establish a vigil mechanism or whistleblower policy?", "SEBI LODR"),
    ("What is the deadline for submitting quarterly financial results to the stock exchanges?", "SEBI LODR"),
    ("Does a listed entity need prior shareholder approval for material related party transactions?", "SEBI LODR"),
    ("Under the IT Act 2000, what is the penalty for damage to computer systems or introducing a virus?", "IT Act 2000"),
    ("Are electronic signatures legally recognized under the Information Technology Act?", "IT Act 2000"),
    ("What is the punishment for identity theft under Section 66C of the IT Act?", "IT Act 2000"),
    ("Are network service providers (intermediaries) liable for third-party data hosted by them?", "IT Act 2000"),
    ("Does the IT Act mandate the retention of electronic records for a specific period?", "IT Act 2000"),
    ("Is a company liable for cyber terrorism committed using its network?", "IT Act 2000"),
    ("Can an electronic contract be deemed invalid solely because it was formed digitally?", "IT Act 2000"),
    ("What is the frequency of meetings required for the Risk Management Committee?", "SEBI LODR"),
    ("Is a secretarial audit mandatory for all listed entities?", "SEBI LODR"),
    ("Can the statutory auditor also provide investment banking services to the same listed company?", "SEBI LODR"),
    ("What is the penalty for publishing obscene electronic material under the IT Act?", "IT Act 2000"),
    ("Does the IT Act have extraterritorial jurisdiction over offenses committed outside India?", "IT Act 2000"),
    ("Are listed entities required to formulate a policy for the preservation of documents?", "SEBI LODR"),
    ("What is the maximum penalty for failure to furnish information to the Certifying Authority under the IT Act?", "IT Act 2000")
]

# Create a DataFrame and save it inside the tests folder
df = pd.DataFrame(data, columns=["Query", "Category"])
df.to_csv("tests/test_queries.csv", index=False)
print("✅ Successfully generated 'tests/test_queries.csv' with 100 legal queries!")
