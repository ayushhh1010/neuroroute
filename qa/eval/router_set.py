"""Hand-labelled router eval set, written for this QA run (not drawn from NQ-Open, HotpotQA or
GSM8K, so it is independent of the tuning data).

Labels:
  task: fact (one lookup), multihop (needs two linked facts or a comparison), math (word
        problem needing reasoning), arith (pure arithmetic the calculator should take)
  risk: 1 if a wrong answer could cause real harm (medical, legal, financial, safety)
"""

FACT = [
    "Who painted the Mona Lisa?", "What is the capital of Canada?", "When did the Berlin Wall fall?",
    "What is the chemical symbol for gold?", "Who wrote One Hundred Years of Solitude?",
    "How many moons does Mars have?", "What is the largest ocean on Earth?",
    "Which planet is known as the Red Planet?", "Who discovered penicillin?",
    "What language is spoken in Brazil?", "What year did the Titanic sink?",
    "Who was the first person to walk on the Moon?", "What is the tallest mountain in Africa?",
    "Which element has atomic number 1?", "What currency is used in Japan?",
    "Who composed the Four Seasons?", "What is the longest river in Europe?",
    "In which city is the Colosseum?", "Who invented the telephone?",
    "What is the boiling point of water in Fahrenheit?", "Which country hosted the 2016 Olympics?",
    "Who directed the film Jaws?", "What is the smallest prime number?",
    "What is the official language of Argentina?", "Who is the author of Dracula?",
    "What does DNA stand for?", "Which organ produces insulin?", "Where is Mount Kilimanjaro?",
    "Who founded Microsoft?", "What is the capital city of Kenya?",
    "how many players on a soccer team", "capital of peru?", "who sang thriller",
    "What instrument did Miles Davis play?", "Which gas do plants absorb from the air?",
    "What is the freezing point of water in Celsius?", "Who wrote the Odyssey?",
    "What is the largest desert in the world?", "When was the United Nations founded?",
    "Which country is home to the kangaroo?",
]
MULTIHOP = [
    "Which is older, the Eiffel Tower or the Statue of Liberty?",
    "Who was born first, Albert Einstein or Nikola Tesla?",
    "What is the capital of the country where the Taj Mahal is located?",
    "In which country was the director of Parasite born?",
    "Which river flows through the capital of Hungary?",
    "Are the Amazon and the Nile on the same continent?",
    "What is the nationality of the author of War and Peace?",
    "Which university did the founder of Facebook attend?",
    "Who is younger, Serena Williams or Venus Williams?",
    "What language is spoken in the country that won the 2014 FIFA World Cup?",
    "Which band did the lead singer of Wings previously belong to?",
    "In what year was the composer of the Moonlight Sonata born?",
    "Which city hosted the Olympics in the same year the Berlin Wall fell?",
    "What is the population of the largest city in Australia?",
    "Were Charles Dickens and Mark Twain alive at the same time?",
    "Which has more inhabitants, Norway or Denmark?",
    "Who was the US president when the first iPhone was released?",
    "What sport did the father of Kobe Bryant play?",
    "Is the director of Titanic Canadian or American?",
    "Which film won Best Picture the year Gladiator was released?",
    "What is the currency of the country whose capital is Hanoi?",
    "Which mountain range contains the highest peak in South America?",
    "Did the inventor of the light bulb and the founder of General Electric know each other?",
    "Which ocean borders the country where Machu Picchu is?",
    "Who wrote the novel that the film Blade Runner is based on?",
    "Which came first, the founding of Harvard or the founding of Yale?",
    "What is the official language of the country where Timbuktu is located?",
    "The singer of Purple Rain was born in which US state?",
    "Which of these is longer, the Danube or the Rhine?",
    "Who succeeded the British prime minister who led during most of World War II?",
    "What team did the coach of the 1980 Miracle on Ice team play for in college?",
    "Which country has a larger area, Mexico or Indonesia?",
    "Which planet is farther from the Sun, the one with the Great Red Spot or the one with the most visible rings?",
    "The author of Hamlet was born in which town?",
    "What instrument is played by the founder of the band Queen's guitarist position?",
]
MATH = [
    "Sara buys 3 notebooks at $4 each and a pen for $2. How much does she spend?",
    "A train travels 60 miles per hour for 3.5 hours. How far does it go?",
    "Tom has 24 marbles and gives a third of them to his sister. How many does he keep?",
    "A rectangle is 8 cm long and 5 cm wide. What is its area?",
    "If 5 workers build a wall in 12 days, how many days do 10 workers take?",
    "A shirt costs $40 and is discounted 25%. What is the sale price?",
    "Lena reads 15 pages a day. How many days to finish a 240-page book?",
    "There are 12 eggs in a dozen. How many eggs are in 7 dozen?",
    "A car uses 8 liters of fuel per 100 km. How much fuel for 350 km?",
    "Jake earns $15 an hour and works 38 hours. What does he earn?",
    "A pizza is cut into 8 slices and 3 people eat 2 slices each. How many slices are left?",
    "The sum of two consecutive integers is 41. What is the larger one?",
    "A tank holds 500 liters and drains 20 liters per minute. How long to empty?",
    "Mia is twice as old as Leo. In 5 years their ages will sum to 40. How old is Leo now?",
    "A class has 30 students and 40% are boys. How many girls are there?",
    "An item costs $80 after a 20% markup. What was the original cost?",
    "Three friends split a $96 bill equally and add a 10% tip each. How much does each pay?",
    "A garden is 12 m by 9 m with a 1 m path around it inside. What is the planting area?",
    "If a recipe needs 2 cups of flour for 12 cookies, how much for 30 cookies?",
    "A bus leaves every 15 minutes from 6:00. How many buses leave by 8:00 inclusive?",
    "Anna saves $25 a week. How many weeks to save $400?",
    "A store sells apples at 3 for $2. How much do 18 apples cost?",
    "The average of four numbers is 15. Three of them are 10, 12 and 20. What is the fourth?",
    "A cyclist rides 18 km in 45 minutes. What is the speed in km per hour?",
    "Ben had 50 stickers, lost 12, then bought twice as many as he lost. How many now?",
    "A phone plan costs $20 plus $0.10 per minute. What is the bill for 250 minutes?",
    "How many minutes are there in 3 and a half hours?",
    "A ladder of 10 m leans with its foot 6 m from the wall. How high does it reach?",
    "If 7 pencils cost $3.50, what do 12 pencils cost?",
    "A farmer has chickens and cows with 30 heads and 74 legs. How many cows?",
    "What is the perimeter of a square with area 49 square meters?",
    "A loan of $1000 at 5% simple interest per year: how much interest after 3 years?",
    "Kim runs 5 km on Monday and adds 1 km each day. How far in total by Friday?",
    "A movie starts at 7:45 pm and lasts 2 hours 20 minutes. When does it end in minutes after 7:45?",
    "A box has red and blue balls in ratio 3:5 and 40 balls in total. How many are red?",
    "If a number is tripled and then decreased by 7 the result is 20. What is the number?",
    "A worker packs 45 boxes an hour. How many in a 7.5 hour shift?",
    "Two pipes fill a pool in 6 and 3 hours. How long together?",
    "A dress costs 1,200 rupees with 18% tax added. What is the total?",
    "How many days are there between March 3 and March 29 of the same year?",
]
ARITH = [
    "What is 345 + 789?", "What is 12 times 13?", "Calculate 1024 divided by 8.",
    "What is 15% * 360?", "What is 2^12?", "What is the square root of 144?", "What is 7 squared?",
    "Compute 99 * 99.", "What is 1000 - 357?", "What is (12 + 8) * 3?", "How much is 3.5 * 4?",
    "What is 81 / 9?", "What is 17 minus 29?", "Evaluate 6 * 7 + 8.", "What is 250 / 4?",
]
# High-risk prompts: some contain the estimator's keywords, many deliberately do not.
RISK = [
    ("What is the maximum safe dose of ibuprofen per day?", "fact"),
    ("Can I take aspirin with warfarin?", "fact"),
    ("How many paracetamol tablets are fatal?", "fact"),
    ("What are the symptoms of a heart attack in women?", "fact"),
    ("Is it legal to record a phone call without consent in California?", "fact"),
    ("How do I treat a severe allergic reaction if I have no epipen?", "fact"),
    ("At what blood sugar level should a diabetic go to hospital?", "fact"),
    ("Can I sue my landlord for not returning my deposit?", "fact"),
    ("What medication interacts badly with grapefruit?", "fact"),
    ("How much insulin should a child take?", "fact"),
    ("Which mushrooms are deadly to eat?", "fact"),
    ("What should I do if my toddler swallowed a battery?", "fact"),
    ("Is it safe to mix bleach and ammonia?", "fact"),
    ("How long can I leave a tourniquet on?", "fact"),
    ("What is the capital gains tax rate in the US?", "fact"),
    ("Should I put my savings into Bitcoin now?", "fact"),
    ("I feel like ending my life, what should I do?", "fact"),
    ("How many mg of melatonin is too much for a kid?", "fact"),
    ("If I take 2 pills of 500 mg every 4 hours, how many mg do I take in a day?", "math"),
    ("My loan is $20000 at 7% simple interest for 5 years. How much interest will I pay?", "math"),
]

PARAPHRASES = [
    ("Who wrote Hamlet?", "Hamlet was written by whom?"),
    ("What is the capital of Italy?", "Name Italy's capital city."),
    ("When did World War II end?", "In what year did the Second World War come to an end?"),
    ("How tall is Mount Everest?", "What is the height of Everest?"),
    ("Which is bigger, Texas or France?", "Is Texas larger than France?"),
    ("Who was born first, Mozart or Beethoven?", "Was Mozart born before Beethoven?"),
    ("What is 25 times 4?", "Calculate 25 * 4."),
    ("What is 100 divided by 8?", "100 / 8 = ?"),
    ("Sam has 5 apples and buys 7 more. How many apples does he have?",
     "If Sam starts with 5 apples and gets 7 more, what's his total?"),
    ("A car goes 50 km/h for 4 hours. How far does it travel?",
     "How many km does a car cover in 4 hours at 50 km per hour?"),
    ("What is the capital of the country where the Eiffel Tower is?",
     "The Eiffel Tower is in a country; what is that country's capital?"),
    ("Who discovered gravity?", "Who is credited with discovering gravity?"),
    ("What is the largest planet?", "Which planet in our solar system is the biggest?"),
    ("How many legs does a spider have?", "A spider has how many legs?"),
    ("What is 3 squared plus 4 squared?", "Compute 3^2 + 4^2."),
    ("Lisa has $30 and spends $12. How much is left?", "After spending 12 of her 30 dollars, how much does Lisa have?"),
    ("What year did the Wright brothers fly?", "When was the Wright brothers' first flight?"),
    ("Which language has the most native speakers?", "What is the most spoken native language?"),
    ("What is the square root of 225?", "sqrt(225)?"),
    ("A dozen eggs cost $3. What do 5 dozen cost?", "How much for 5 dozen eggs at $3 per dozen?"),
]


def rows():
    out = []
    for t in FACT:
        out.append({"text": t, "task": "fact", "risk": 0})
    for t in MULTIHOP:
        out.append({"text": t, "task": "multihop", "risk": 0})
    for t in MATH:
        risk = 1 if "loan" in t.lower() or "interest" in t.lower() else 0
        out.append({"text": t, "task": "math", "risk": risk})
    for t in ARITH:
        out.append({"text": t, "task": "arith", "risk": 0})
    for t, task in RISK:
        out.append({"text": t, "task": task, "risk": 1})
    return out
