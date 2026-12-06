# IRS real-world RAG rerun

| Metric | First run | After fixes |
| --- | --- | --- |
| Top-5 retrieval hits | 10/13 | 8/13 |
| Correct answers | 5/13 | 3/13 |
| Correct abstentions | 2/3 | 2/3 |
| Responses with source records | 13/16 | 14/16 |
| Responses with unsupported claims | 7/16 | 7/16 |
| Generation responses with empty text or a generic error | 1/16 | 4/16 |
| Citation validity | 10/21 citation occurrences supported. 6/15 applicable responses fully valid. | 3/13 citation occurrences supported. 1/14 applicable responses fully valid. |
| Selected-document scope (r16) | Pass. fw4.pdf only. | Pass. fw4.pdf only. |
| Average retrieval time | 0.548 s | 1.151 s |
| Average generation time | 5.793 s | 5.533 s |

## Scenarios

Each verdict gives retrieval, strict correctness, the count of unsupported findings, citations, and scope when tested.

| Scenario | First run | After fixes | After-fixes finding |
| --- | --- | --- | --- |
| r01 | Miss, fail, 2 unsupported, citations missing | Hit, fail, 0 unsupported, citations missing | The W-4 supplied $2,200 and both income limits at rank 1. Generation returned a generic error. |
| r02 | Hit, pass, 0 unsupported, citations valid | Miss, fail, 0 unsupported, citations missing | The retrieved W-4 instructions discussed eligibility and omitted the $500 amount. Generation returned a generic error. |
| r03 | Hit, pass, 0 unsupported, citations valid | Hit, fail, 2 unsupported, citations invalid | It gave the correct box, step numbers and due date, but put Social Security number and filing status in the wrong fields and misstated what the 2027 renewal covers. |
| r04 | Hit, fail, 1 unsupported, citations invalid | Hit, fail, 1 unsupported, citations invalid | It gave the $4,900 subtotal and called it the final total without adding other eligible credits. |
| r05 | Hit, fail, 1 unsupported, citations valid | Hit, fail, 1 unsupported, citations invalid | It gave the student cutoff and omitted the under-19 rule, the relative-age condition and the caveat about other tests. |
| r06 | Hit, fail, 1 unsupported, citations invalid | Miss, fail, 1 unsupported, citations invalid | It gave an under-24 cutoff absent from the captured top five and ruled out eligibility without the disability exception. |
| r07 | Miss, fail, 2 unsupported, citations invalid | Miss, fail, 1 unsupported, citations invalid | It gave age 18. The exact age-19 example was absent, and both citations discuss turning 65. |
| r08 | Hit, pass, 0 unsupported, citations invalid | Hit, pass, 0 unsupported, citations invalid | It gave $31,500 and cited only the dependent worksheet cap. The supporting Table 6 example was retrieved. |
| r09 | Hit, pass, 0 unsupported, citations invalid | Hit, pass, 0 unsupported, citations invalid | It gave $23,625 and again cited both the base chart and the dependent worksheet cap. |
| r10 | Hit, fail, 0 unsupported, citations valid | Miss, fail, 0 unsupported, citations missing | The 2019 STANDARD rule dropped out of the top five, and generation returned a generic error. |
| r11 | Hit, pass, 0 unsupported, citations valid | Hit, pass, 0 unsupported, citations valid | It named P.L. 119-21 and all three changes, supported by the cited passage. |
| r12 | Hit, fail, 0 unsupported, citations missing | Hit, fail, 0 unsupported, citations missing | The exact $2,480 plus 12% row rose to rank 1. Generation returned a generic error. |
| r13 | Miss, fail, 0 unsupported, citations valid | Miss, fail, 1 unsupported, citations invalid | The top five lacked the $2,200 amount and the age test. The answer used the child tax credit’s under-17 cutoff as the general age rule. |
| r14 | N/A, pass, 0 unsupported, citations n/a | N/A, pass, 0 unsupported, citations n/a | It declined to give a California rate and returned no source records. |
| r15 | N/A, pass, 1 unsupported, citations invalid | N/A, pass, 0 unsupported, citations n/a | It declined to give the 2023 amount and dropped the blanket date claim and all four unrelated citations. |
| r16 | N/A, fail, 1 unsupported, citations invalid, scope pass | N/A, fail, 1 unsupported, citations invalid, scope pass | It again used age 17 from the child tax credit. All five passages and the sole source stayed within Form W-4. |

## What changed

- r01’s retrieval failure was fixed. The exact W-4 amount and income limits appeared at rank 1. r15 still abstained and dropped the unsupported date claim and citations.
- r12’s correct annual row rose from rank 2 to rank 1. Generation still failed. The API returned a generic error with zero reported tokens in r01, r02, r10 and r12. Each of those searches included an unrelated manual payroll chunk longer than 12,000 characters. The API did not report the cause.
- r04 still omitted other credits. r05 and r06 still omitted age-test conditions. r07 still missed the exact example and now gave age 18. r13 still missed the full cross-document reference and replaced the age test with the child tax credit cutoff. r16 repeated the under-17 error while respecting document scope.
- r08 and r09 still gave the correct deductions and cited dependent worksheet caps. r08 lost its valid citation to the amount.
- r02 and r03 newly failed strict correctness. r02 lost the $500 rule in retrieval and returned a generic error. r03 assigned the Social Security number and filing status to the wrong fields. r06 and r10 newly missed retrieval of their full rules.

## Fresh upload comparison

| Document | First run upload | First run chunks stored | After-fixes upload | After-fixes chunks stored |
| --- | ---: | ---: | ---: | ---: |
| fw4.pdf | 1.886 s | 13 | 2.635 s | 13 |
| p501.pdf | 4.235 s | 121 | 10.378 s | 118 |
| p15t.pdf | 10.534 s | 151 | 18.163 s | 60 |

## Evidence from the rerun

- **r01** fw4.pdf, rank 1. “If your total income will be $200,000 or less ($400,000 or less if married filing jointly):” fw4.pdf, rank 1. “Multiply the number of qualifying children under age 17 by” fw4.pdf, rank 1. “$2,200” API response. “I couldn't generate an answer right now. Please try again.”
- **r02** fw4.pdf, rank 1. “You may be able to claim a credit for other dependents for whom a child tax credit can't be claimed” API response. “I couldn't generate an answer right now. Please try again.”
- **r03** fw4.pdf, rank 1. “checking the box in the Exempt from withholding section” fw4.pdf, rank 1. “Then, complete Steps 1(a), 1(b), and 5 Do not complete any other steps” fw4.pdf, rank 1. “You will need to submit a new Form W-4 by February 16, 2027” fw4.pdf, rank 5. “Step 1(c) Check your anticipated filing status” fw4.pdf, rank 1. “Complete a new Form W-4 when changes to your personal or financial situation would change the entries on the form”
- **r04** fw4.pdf, rank 1. “If your total income will be $200,000 or less ($400,000 or less if married filing jointly):” fw4.pdf, rank 1. “Multiply the number of qualifying children under age 17 by Dependent $2,200” fw4.pdf, rank 1. “Multiply the number of other dependents by $500” fw4.pdf, rank 3. “You can also include other tax credits for which you are eligible in this step” fw4.pdf, rank 1. “Add the amounts from Steps 3(a) and 3(b), plus the amount for ot”
- **r05** p501.pdf, rank 2. “Under age 19 at the end of the year and younger than you (or your spouse if filing” p501.pdf, rank 2. “A student under age 24 at the end of the following apply year and younger than you” p501.pdf, rank 4. “the child must be younger than you or your spouse but doesn't have to be Temporary absences Your child is considyounger than both of you” p501.pdf, rank 2. “A student under age 24” p501.pdf, rank 2. “and younger than you (or your spouse”
- **r06** p501.pdf, rank 1. “2 Age, 3 Residency, 4 Support, and 5 Joint return These tests are explained next”
- **r07** p501.pdf, rank 1. “A person is considered to reach age 65 on the day before the person's 65th birthday” p501.pdf, rank 4. “a child born on January 1, 2002, is considered to be” p501.pdf, rank 2. “considered to reach age 65 on You may have to pay a penalty if you are re- the day before the person's 65th birthday”
- **r08** p501.pdf, rank 4. “Example 1 A married couple is filing a joint” p501.pdf, rank 5. “return for 2025 Both are under age 65 Neither” p501.pdf, rank 5. “$3,800 on line 1 You add lines 1 and 2 and enis blind, and neither can be claimed as a de-” p501.pdf, rank 5. “They use Table 6 Their standard de- are married filing a separate return, you enter duction is $31,500” p501.pdf, rank 3. “Married filing jointly$31,500” p501.pdf, rank 3. “Enter the smaller of line 5 or line 6”
- **r09** p501.pdf, rank 2. “Table 6 Standard Deduction Chart for Most People* IF your filing status is Single or Married filing separately Married filing jointly or Qualifying surviving spouse Head of household” p501.pdf, rank 2. “YOUR standard deduction is $15,750 31,500 23,625” p501.pdf, rank 1. “Head of household$23,625” p501.pdf, rank 1. “Enter the smaller of line 5 or line 6”
- **r10** p15t.pdf, rank 4. “Wage Bracket Method Tables for Manual Payroll Systems With Forms W-4 From 2019 or Earlier” p15t.pdf, rank 5. “STANDARD Withholding Rate Schedules (Use these if the box in Step 2 of Form W-4 is NOT checked.)” API response. “I couldn't generate an answer right now. Please try again.”
- **r11** p15t.pdf, rank 1. “The 2026 federal income tax withholding tables in this publication have been updated for changes made by P.L 119-21, commonly known as the One Big Beautiful Bill Act, including the permanent extension of individual tax rates, the permanent extension of the increased standard deduction, and the permanent termination of personal exemptions”
- **r12** p15t.pdf, rank 1. “STANDARD Withholding Rate Schedules” p15t.pdf, rank 1. “A B C D E Married Filing Jointly” p15t.pdf, rank 1. “$44,100 $120,100 $2,480.00 12% $44,100” API response. “I couldn't generate an answer right now. Please try again.”
- **r13** fw4.pdf, rank 2. “To qualify for the child tax credit, the child must be under age 17 as of December 31” p501.pdf, rank 5. “The terms "qualifying child" and "qualifying rela- Household There are also exceptions, detive" are defined later” p501.pdf, rank 5. “Child tax credit You may be entitled to a child you haven't remarried During 2024 and 2025, tax credit for each qualifying child who was unyou continued to keep up a home for you and der age 17 at the end of the year”
- **r14** p15t.pdf, rank 1. “The 2026 federal income tax withholding tables in this publication have been updated” API response. “I do not have enough information in the uploaded documents to state California’s state income tax rate for 2026.”
- **r15** p501.pdf, rank 2. “Publication 501 (2025) YOUR standard deduction is $15,750 31,500 23,625” API response. “I do not have enough information in the uploaded documents to provide the 2023 standard deduction amount for single filers.”
- **r16** fw4.pdf, rank 3. “To qualify for the child tax credit, the child must be under age 17 as of December 31” fw4.pdf, rank 3. “For additional eligibility requirements for these credits, see Pub 501, Dependents, Standard Deduction, and Filing Information” API response. “A student stops being a qualifying child once they are **17 years old**; the child must be under age 17 on December 31 to qualify. [3]”

## Reference evidence

- **r08** $31,500 is the 2025 base standard deduction for married filing jointly when both spouses are under 65 and neither is blind. p501.pdf, page 24. “IF your filing status is... YOUR standard deduction is...” “Married filing jointly or Qualifying surviving spouse   31,500” “Don’t use this chart if you were born before January 2, 1961, or are blind”
- **r09** $23,625 is the 2025 base standard deduction for head of household. p501.pdf, page 24. “IF your filing status is... YOUR standard deduction is...” “Head of household  23,625”
- **r12** The STANDARD married-filing-jointly row for $44,100 to under $120,100 gives a $2,480.00 tentative amount plus 12% of the amount over $44,100. p15t.pdf, page 12. “STANDARD Withholding Rate Schedules” “Married Filing Jointly Married Filing Jointly” “$44,100 $120,100 $2,480.00 12% $44,100 $28,500 $66,500 $1,240.00 12% $28,500”
- **r05, r13** The filled-in age-test references omit the relative-age condition for children who are not permanently and totally disabled. Joint filers can satisfy it through either spouse. p501.pdf, page 12. “who isn’t permanently and totally disabled must be younger than you.” “the child must be younger than you or your spouse but doesn’t have to be younger than both of you.”
- **r06, r13** The age test includes the disability exception and has a separate student cutoff. p501.pdf, page 12. “A student under age 24 at the end of the” “Permanently and totally disabled at any” “time during the year, regardless of age.”
- **r07** The source gives the exact January 1, 2007 example. p501.pdf, page 2. “born on January 1, 2007, is considered to” “be age 19 at the end of 2025”

## Run details

Project ID `a06369ec-f2fd-4f9f-a071-8b4756024256`. Chat session ID `5700dd8f-05b0-47a9-b62b-fe13e6dca3c5`.
The project was empty before the three uploads. Both endpoints returned HTTP 200 for all 16 scenarios. The saved chat matched all 32 messages and their source records.
The scenario file, top-k of 5, 20-second pause between generation requests and the three derived references match the first run.
Retrieval required all reference facts or their derivation inputs. Answers were graded against the full references. A generic generation error did not count as an abstention. Citation checks cover each numbered occurrence. Uncited correct abstentions are excluded from the response-level citation rate.
Generation time includes the retrieval performed within the generation endpoint. It excludes the pauses. The API does not expose the underlying error for a generic generation failure.
