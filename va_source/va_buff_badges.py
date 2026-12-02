"""Badge format hints for the bundled player buff catalog.

The detector reads the actual HUD text. These hints only help resolve
ambiguous glyphs and don't supply values or start timers on their own.
"""

# PoE2DB per-effect pages expose IsShowCount, or a visible stacking effect.
# IsShowCount identifies a displayed number. Energy-based skills still
# rely on the captured glyph to determine whether to show a percent sign.
# https://poe2db.tw/us/Cast_on_Critical
# Ghost Shroud uses the bundled Ghost Dance artwork and catalog name.
# https://poe2db.tw/us/Wind_Dancer
# https://poe2db.tw/us/Ghost_Shroud
# https://repoe-fork.github.io/poe2/buff_visuals.html
_VALUE_BUFFS = (
    "Arctic Armour",
    "Barrier Invocation",
    "Briarpatch",
    "Cast on Block",
    "Cast on Critical",
    "Cast on Death",
    "Cast on Elemental Ailment",
    "Cast on Freeze",
    "Cast on Ignite",
    "Cast on Melee Kill",
    "Cast on Melee Stun",
    "Cast on Minion Death",
    "Cast on Shock",
    "Cast when Stunned",
    "Cast while Channelling",
    "Chaos Surge",
    "Charged Staff",
    "Elemental Invocation",
    "Explosive Rhythm",
    "Feral Invocation",
    "Fire Spell on Hit",
    "Ghost Dance",
    "Herald of Thunder",
    "Iron Ward",
    "Jade",
    "Khatals Rejuvenation",
    "Midnight Zenith",
    "Plague Bearer",
    "Ritual Sacrifice",
    "Runefathers Boast",
    "Savage Fury",
    "Sorcery Ward",
    "Spellslinger",
    "Tailwind",
    "Unbound Potential",
    "Wind Dancer",
)

# Documented buff or shrine duration. The same icon can be used for a
# permanent effect, so the detector still requires visible timer text.
# https://poe2db.tw/us/Arcane_Surge
# https://poe2db.tw/us/Freezing_Mark
# https://poe2db.tw/us/Onslaught
# https://poe2db.tw/us/Shrine
_TIMED_BUFFS = (
    "Acceleration Shrine",
    "Amethyst Charm",
    "Antidote Charm",
    "Arakaali Shrine",
    "Arcane Surge",
    "Brutal Shrine",
    "Charged Shrine",
    "Cleansing Charm",
    "Convalescence",
    "Covetous Shrine",
    "Diamond Shrine",
    "Divine Shrine",
    "Dousing Charm",
    "Dreamers Might",
    "Echoing Shrine",
    "Elemental Archon",
    "Enduring Shrine",
    "Enlightening Shrine",
    "Everlasting Sacrifice",
    "Explosive Fervour",
    "Finality",
    "Freezing Mark",
    "Freezing Shrine",
    "Gloom Shrine",
    "Golden Charm",
    "Greed Shrine",
    "Grounding Charm",
    "Helbryms Composure",
    "Hexing Shrine",
    "Ice Bite",
    "Impenetrable Shrine",
    "Lunar Blessing",
    "Lunaris Shrine",
    "Meteoric Shrine",
    "Onslaught",
    "Replenishing Shrine",
    "Resistance Shrine",
    "Ruby Charm",
    "Sapphire Charm",
    "Seeking Shrine",
    "Shrouded Shrine",
    "Silver Charm",
    "Skeletal Shrine",
    "Solaris Shrine",
    "Staunching Charm",
    "Stone Charm",
    "Tempest Shrine",
    "Thawing Charm",
    "Thorned Shrine",
    "Topaz Charm",
    "Tsoagoth Shrine",
    "Verisium Infusion",
    "Voltaic Mark",
)

# The supplied HUD capture shows both fields on Guard and Scavenged Plating.
# The other entries have documented timed stacks.
# https://poe2db.tw/us/Charges
# https://poe2db.tw/us/Druidic_Prowess
# https://poe2db.tw/us/Guard
# https://poe2db.tw/us/Purple_Flame_of_Chayula
# https://poe2db.tw/us/Scavenged_Plating
_TIMED_VALUE_BUFFS = (
    "Druidic Prowess",
    "Endurance Charge",
    "Frenzy Charge",
    "Guard",
    "Power Charge",
    "Purple Flame of Chayula",
    "Scavenged Plating",
)

BUFF_BADGE_TYPES = {
    **dict.fromkeys(_VALUE_BUFFS, "value"),
    **dict.fromkeys(_TIMED_BUFFS, "timer"),
    **dict.fromkeys(_TIMED_VALUE_BUFFS, "value_and_timer"),
}
