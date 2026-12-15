"""The only words model-written (uncited) copy may use: audience and action language.

Deliberately absent: product nouns (access, data, mobile, offline, report, dashboard),
commercial terms (month, charge, money, promise, contract), places and brand names.
To allow an industry word, add it to data/brand_docs/allowed_words.txt after checking it.
"""
VOCABULARY = frozenset("""
a about across actually after again ahead an and another are around as ask at away back be
before behind being better between big bit book bottleneck bottlenecks bring busy but buy by
call calm calmer can care chaos chase chasing check choose chore chores clarity clear clearer
click close comment compare complex confidence confident confusion context control could
crew daily day days deadline deadlines decide decision decisions delay delays demo
department departments did different differently director directors discover do does doing
done down download draft each early effort email emails end enough even explore faster fewer
find finding fire firefighting fit fits focus focused follow for forward friction from future
gap gaps get getting give go goals going good grow growing growth guess guesswork had hand
handled handoff handoffs happen happening happens hard has have head hidden hold holding how
how's if imagine in inbox inefficient inside instead into is join juggling just keep keeping
know last late lead leader leaders leading learn less let let's like little load long longer
look looking lose losing lost lot make makes making manage manager managers managing manual
many map matter matters may me meet meeting meetings mess messy might miss missed missing
mix moment momentum more most move moving much must need needs never new next now of off
often on once onto open operate operating operation operational operations or order other
out over owner owners ownership pace pain past path people pick picture piece pieces pile
piling pipeline plan planning point points practical priorities priority problem problems process
processes progress project projects pull push put question questions quiet quietly rally
read ready real really reason reclaim register repeat repetitive request rest rethink
revenue right routine run running sales same save say scale scattered schedule see seeing
send set share shift should show sign simple simpler simplify slip slipping slow slowing
slows small smarter smoother so solve some someone something sooner sort spend spending
spot stack stage stall stalled stalling start status stay step steps still stop story
straight strategy stress stuck swipe switch switching take takes talk tap task tasks team
team's teams tell than thank that the their them then there these they thing things think
this those through time tired to today today's together tomorrow too touch track try turn
unclear under understand unlock until up update updates upon us use useful usual via view
visit wait waiting want wasted watch way ways we week weeks well what what's when where
which while who who's whole why will with within wonder wondering work workday workflow
workflows working works worth would write year yes yet you you're your yours yourself
b2b saas marketing finance technology manufacturing logistics services business businesses
company companies enterprise startup startups founders executives decision-makers makers
linkedin instagram youtube
""".split())

# Extra ordinary words for an executive tone, used only by cited-claim copy (cited_copy.py).
# Not added to VOCABULARY, so `--copy-mode strict` behaves exactly as before.
# Never add claim or social-proof words here (reduce, improve, secure, results, customers ...).
EXECUTIVE_WORDS = frozenset("""
accountable accountability align aligned alignment beat beats board boardroom cadence
commit commitment commitments decisive deserve deserves discipline drift earn execute
execution executive leadership maintain measurable outcome outcomes own owns predictable
quarter quarterly remove rigor risk risks strategic surprise surprises visibility
visible win wins
""".split())
