# VaalAuras

VaalAuras is a free, open-source overlay for Path of Exile 2. While tracking is active, it continuously reads the on-screen HUD to display timers and alerts. Its hotkeys control the overlay. All gameplay inputs are performed by the player. VaalAuras sends no keystrokes, mouse clicks, or gameplay commands to the game, and does not read game memory or modify the game client. VaalAuras is not affiliated with or endorsed by Grinding Gear Games.

[![Discord](https://img.shields.io/badge/Discord-Join-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/GQVy8uUBW)
[![Twitch](https://img.shields.io/badge/Twitch-Follow-9146FF?style=for-the-badge&logo=twitch&logoColor=white)](https://twitch.tv/icddsayaka)
[![Patreon](https://img.shields.io/badge/Patreon-Support-F96854?style=for-the-badge&logo=patreon&logoColor=white)](https://patreon.com/SayakaNyokota)

![VaalAuras](https://i.imgur.com/QNJpRvk.png)

# Features

VaalAuras tracks:
- Resources - Life, Mana, Energy Shield, Ward, Spirit, Rage, and Darkness. Set up visual alerts for low Life or Mana and full Rage or Darkness. The overlay also supports Life and Mana overflow.
- Ability cooldowns and Glory - See how long until a tracked ability is ready. Set its icon to glow when the cooldown ends or when a tracked Glory skill reaches 100% Glory.
- Buffs and debuffs - See which tracked effects are active on your character. You can set the app to only display auras you want to see. Want to see only curses or ailments? Nothing is stopping you. You can also set up glow effects for each buff or debuff that is in the game.
- Charms - See which charms are equipped and their current charge counts.
- Flasks - See the charge levels of your Life and Mana Flasks.

Sound alerts:
- Assign sounds to individual events like abilities, Glory skills, buffs, debuffs, and flasks. You can also set sounds for low Life, low Mana, full Rage, and full Darkness. Choose built in sounds or use your own .ogg file, with a separate volume setting for each alert.

VaalAuras automatically detects your abilities, charms and flasks, although you have to input cooldown of your abilities manually inside 'Skills' tab.

https://github.com/user-attachments/assets/c92c28bd-c197-411a-bc73-3e765c67052c

The app is inspired by World of Warcraft addons so EVERY feature is fully customizable - from colors, size to text.

- You can edit your layout either in app's built in Edit Mode or alternatively press CTRL + ALT + L to open an in-game layout editor. 
- You can save, export and import themes between your characters or your friends.
- App has 5 distinct themes, 4 of them inspired by Path of Exile 2 visual design and 1 clean, modern theme

There is so much customization available to discover that writing it all here would make this already big wall of text thrice the size.

https://github.com/user-attachments/assets/c3185c09-bc86-41fe-b7b0-4998fac4204e

# Performance

We put enormous amounts of effort for the app to be as light on your hardware as possible, though there are limits.
In combat, with open overlay and using CUDA acceleration as an example, the cost is basically non existent. Almost every heavy task is offloaded to tensor cores of your GPU.
Performance graph for GPU displays the load on these cores, not your actual CUDA cores.

The app takes ~150mb of RAM and ~400mb of VRAM to run. Cost may vary depending on which detection system you're using.

Test platforms:
7800X3D + RTX 5060Ti
9850X3D + RTX 5070

![Performance](https://i.imgur.com/enWAetj.png)

## Download and install

Get the installer for your platform from the [latest release](https://github.com/dopalone666/VaalAurasReleases/releases/latest).
Optionally, go to [VaalAuras Website](https://vaalauras.com) and click on download.

### Size

CUDA version takes ~5GB of space.
DirectML/ROCM takes half of that so ~2.5GB.

### Windows (64-bit)

1. Download `VaalAurasSetup.exe`.
2. Run the installer and follow the prompts.
3. Open **VaalAuras** from the Start menu.

### Linux (x86-64)

1. Download `VaalAurasSetup-linux-x86_64.sh`.
2. Open a terminal in the download folder and run:

   ```bash
   bash ./VaalAurasSetup-linux-x86_64.sh
   ```

3. Follow the installer prompts, then open **VaalAuras** from your application menu.

## Updating VaalAuras

If there is a newer version you will receive a notification in app itself, alternatively you can click on 'Check for updates' to do it manually.

## Guides and more info

Visit [vaalauras.com](https://vaalauras.com) for setup guides, configuration help, and more information.
