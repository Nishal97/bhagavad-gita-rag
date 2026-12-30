"""A guide from life problems to verses. Edit this file to change which verse the app offers.

name:    what the model picks from
about:   the situations it covers, in everyday words
verses:  the best verse first; later ones are used when the first was already given in the chat
meaning: the teaching in plain words, which the model builds its advice on
"""

THEMES = [
    {
        "name": "heartbreak",
        "about": "divorce, break-up, separation, rejection by someone loved",
        "verses": ["2.14", "2.56", "18.58"],
        "meaning": "Pain is real, but it comes and goes like the seasons. You can be patient with "
                   "it and get through it. You are more than what has happened to you.",
    },
    {
        "name": "bereavement",
        "about": "someone has died, mourning, missing someone who is gone",
        "verses": ["2.20", "2.13", "2.27"],
        "meaning": "What is deepest in a person is not ended by death. Even so, grieving is a sign "
                   "of love and takes time. There is no need to hurry it.",
    },
    {
        "name": "setback",
        "about": "passed over, failed, lost a job, unfair result, disappointment, effort not rewarded",
        "verses": ["2.47", "2.48", "2.40"],
        "meaning": "You control the effort you give, not the result. A result does not measure your "
                   "worth, and good effort is never wasted.",
    },
    {
        "name": "direction",
        "about": "stuck, lost, no purpose, not knowing what to do with life, unsure of the right path",
        "verses": ["3.35", "18.47", "2.41"],
        "meaning": "Your own path, walked imperfectly, is better than someone else's walked well. "
                   "Look at your own nature and duties, and start with a small step.",
    },
    {
        "name": "worry",
        "about": "anxiety, stress, exams, overthinking, fear of what might happen, can't sleep",
        "verses": ["2.50", "6.35", "6.26"],
        "meaning": "Worry comes from living in the outcome. Bring your whole attention back to the "
                   "one thing in front of you, and do that well.",
    },
    {
        "name": "hard choice",
        "about": "a frightening or difficult decision, scared to act, putting something off, leaving a job",
        "verses": ["3.8", "2.3", "18.48"],
        "meaning": "Acting is better than being frozen. No choice is free of flaws, so take a "
                   "considered step instead of waiting for certainty.",
    },
    {
        "name": "anger",
        "about": "losing one's temper, rage, irritation, shouting, resentment boiling over",
        "verses": ["2.63", "16.2", "5.23"],
        "meaning": "Anger clouds judgment, so we act against what we care about. The moment to "
                   "act is before it takes over: notice it, pause, then choose.",
    },
    {
        "name": "envy",
        "about": "jealousy, comparing oneself with others, feeling less successful than friends",
        "verses": ["4.22", "3.35", "12.15"],
        "meaning": "Peace comes from not competing. Someone else's success takes nothing from you, "
                   "and your path is not theirs.",
    },
    {
        "name": "guilt",
        "about": "regret, shame, a mistake one made, unable to forgive oneself",
        "verses": ["4.36", "9.30", "6.5"],
        "meaning": "No one is beyond starting again. Understanding what went wrong, and acting "
                   "differently now, matters more than punishing yourself.",
    },
    {
        "name": "being wronged",
        "about": "betrayed, cheated or hurt by someone, whether to forgive, a conflict with family",
        "verses": ["12.13", "6.9", "16.2"],
        "meaning": "Letting go of ill will frees you from carrying it. That does not mean what they "
                   "did was fine, or that you must trust them again or give up what is yours.",
    },
    {
        "name": "loneliness",
        "about": "feeling alone, isolated, unloved, far from home, having no friends",
        "verses": ["6.30", "5.29", "10.20"],
        "meaning": "The same life is in every person, so you are never truly cut off. Small acts of "
                   "friendliness and service help you feel that connection.",
    },
    {
        "name": "low confidence",
        "about": "self-doubt, feeling not good enough, being criticised, caring what others think",
        "verses": ["6.5", "12.18", "2.40"],
        "meaning": "Be a friend to yourself, not an enemy. Praise and blame both pass, and neither "
                   "decides who you are.",
    },
    {
        "name": "bad habits",
        "about": "addiction, cravings, lack of discipline, distraction, too much phone or food",
        "verses": ["6.26", "6.35", "6.17"],
        "meaning": "The mind wanders and is hard to steady, but it can be trained. Each time you "
                   "slip, gently begin again. Practice counts more than perfection.",
    },
    {
        "name": "general",
        "about": "any other personal problem or question about how to live",
        "verses": ["2.48", "3.19", "17.16"],
        "meaning": "Do what is right in front of you with care, keep an even mind whether it goes "
                   "well or badly, and act for the good of others too.",
    },
]

BY_NAME = {theme["name"]: theme for theme in THEMES}
