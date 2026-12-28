# Attribution label rules (fixed 2026-12-22 before any labeling)

Question per record: **is this news item about the tagged ticker's company?**

1 = related. The company is the main subject, or a principal party to the main
event: its results, guidance, products, stock move, filings, executives acting
for it, deals it is a party to (acquirer, target, named partner, customer
award), an analyst rating/target ON it, legal/regulatory action on it, an
opinion/analysis piece whose subject is its stock.

0 = unrelated. The company is incidental: named as a peer, comparison,
supplier/customer context, venue or platform; a broker/research firm making a
call on another company; a market/sector roundup or listicle of several names
with no lead company; a different company/instrument sharing the name or
symbol; a quote/option-chain/reference page with no news; a fund/ETF that
merely holds it.

? = cannot tell from headline + snippet (excluded from metrics, counted).

Labels are made from ticker, company name, headline and summary snippet only,
without the classifier's verdict. The dev half may be used to fix rules; the
test half is scored once after rules are frozen.
