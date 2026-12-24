//! What `set_entity_data` says about an entity: its custom name and the item it shows.

use crate::protocol::{BinReader, ProtocolTable};
use crate::types::Result;

/// Numbers of the data types that all supported versions share.
mod kind {
    pub const BYTE: i32 = 0;
    pub const INT: i32 = 1;
    pub const LONG: i32 = 2;
    pub const FLOAT: i32 = 3;
    pub const STRING: i32 = 4;
    pub const TEXT: i32 = 5;
    pub const OPTIONAL_TEXT: i32 = 6;
    pub const ITEM: i32 = 7;
    pub const BOOLEAN: i32 = 8;
    pub const DIRECTION: i32 = 12;
}

const END: u8 = 0xFF;
const FLAGS: u8 = 0;
const CUSTOM_NAME: u8 = 2;

/// Fields that a packet does not mention are `None`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EntityData {
    pub sneaking: Option<bool>,
    pub invisible: Option<bool>,
    pub custom_name: Option<Option<String>>,
    /// Item name without `minecraft:`, or `None` inside for an empty frame.
    pub item: Option<Option<String>>,
    /// Eighths of a turn. Only item frames have it.
    pub item_rotation: Option<u8>,
    /// Side that a frame or painting faces: down, up, north, south, west, east.
    pub facing: Option<u8>,
}

impl EntityData {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Reads as far as it understands. Values are sorted, and nothing after an unknown type matters.
pub(crate) fn read_entity_data(r: &mut BinReader<'_>, protocol: &ProtocolTable) -> EntityData {
    let mut data = EntityData::default();
    let mut item_index = None;
    while let Ok(index) = r.read_u8() {
        if index == END || read_value(r, index, protocol, &mut data, &mut item_index).is_err() {
            break;
        }
    }
    data
}

fn read_value(
    r: &mut BinReader<'_>,
    index: u8,
    protocol: &ProtocolTable,
    data: &mut EntityData,
    item_index: &mut Option<u8>,
) -> Result<()> {
    match r.read_varint()? {
        kind::BYTE if index == FLAGS => {
            let flags = r.read_u8()?;
            data.sneaking = Some(flags & 0x02 != 0);
            data.invisible = Some(flags & 0x20 != 0);
            Ok(())
        }
        kind::BYTE | kind::BOOLEAN => r.skip(1),
        kind::FLOAT => r.skip(4),
        kind::LONG => r.read_varlong().map(drop),
        kind::STRING => r.read_string().map(drop),
        kind::TEXT => read_text(r).map(drop),
        kind::INT => {
            let value = r.read_varint()?;
            // Turning an item sends its rotation alone. The numbers are those of item frames.
            let expected = item_index.map_or(
                if protocol.frames_store_direction() {
                    10
                } else {
                    9
                },
                |item| item + 1,
            );
            if index == expected {
                data.item_rotation = Some(value.rem_euclid(8) as u8);
            }
            Ok(())
        }
        kind::OPTIONAL_TEXT => {
            let text = if r.read_bool()? {
                Some(read_text(r)?)
            } else {
                None
            };
            if index == CUSTOM_NAME {
                data.custom_name = Some(text.filter(|text| !text.trim().is_empty()));
            }
            Ok(())
        }
        kind::DIRECTION => {
            data.facing = Some(r.read_varint()?.clamp(0, 5) as u8);
            Ok(())
        }
        kind::ITEM => {
            *item_index = Some(index);
            if r.read_varint()? <= 0 {
                data.item = Some(None);
                return Ok(());
            }
            let number = r.read_varint()?;
            data.item = Some(protocol.item_name(number).map(str::to_owned));
            let (added, removed) = (r.read_varint()?, r.read_varint()?);
            if added != 0 || removed != 0 {
                // Enchantments and the like have no length, so look from the end instead.
                if let [.., at, int, turn @ 0..8, END] = *r.rest()
                    && at == index + 1
                    && i32::from(int) == kind::INT
                {
                    data.item_rotation = Some(turn);
                }
                r.skip(r.remaining())?;
            }
            Ok(())
        }
        other => Err(crate::ReplayError::Protocol(format!(
            "Entity data type {other} is not needed"
        ))),
    }
}

/// Plain text of a chat component.
fn read_text(r: &mut BinReader<'_>) -> Result<String> {
    let tag = r.read_u8()?;
    let mut text = String::new();
    append_text(r, tag, &mut text, 0)?;
    Ok(without_codes(&text))
}

fn append_text(r: &mut BinReader<'_>, tag: u8, text: &mut String, depth: u32) -> Result<()> {
    if depth > 64 {
        return Err(crate::ReplayError::Protocol(
            "Text is nested too deep".into(),
        ));
    }
    match tag {
        8 => {
            let length = r.read_u16_be()? as usize;
            text.push_str(&String::from_utf8_lossy(r.read_bytes(length)?));
        }
        9 => {
            let element = r.read_u8()?;
            for _ in 0..r.read_i32_be()?.max(0) {
                append_text(r, element, text, depth + 1)?;
            }
        }
        10 => {
            // The order of the fields is arbitrary, but the text itself comes first.
            let (mut own, mut extra) = (String::new(), String::new());
            loop {
                let child = r.read_u8()?;
                if child == 0 {
                    break;
                }
                let length = r.read_u16_be()? as usize;
                match r.read_bytes(length)? {
                    // Lists of mixed parts wrap plain strings in a nameless field.
                    b"text" | b"" => append_text(r, child, &mut own, depth + 1)?,
                    b"translate" if own.is_empty() => append_text(r, child, &mut own, depth + 1)?,
                    b"extra" => append_text(r, child, &mut extra, depth + 1)?,
                    _ => r.skip_nbt_payload(child, depth + 1)?,
                }
            }
            text.push_str(&own);
            text.push_str(&extra);
        }
        other => r.skip_nbt_payload(other, depth)?,
    }
    Ok(())
}

/// Removes formatting such as `§c`.
fn without_codes(text: &str) -> String {
    let mut clean = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '§' {
            chars.next();
        } else {
            clean.push(c);
        }
    }
    clean
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(protocol: &ProtocolTable, bytes: &[u8]) -> EntityData {
        read_entity_data(&mut BinReader::new(bytes), protocol)
    }

    fn varint(value: usize) -> Vec<u8> {
        if value < 128 {
            vec![value as u8]
        } else {
            vec![(value & 127) as u8 | 128, (value >> 7) as u8]
        }
    }

    #[test]
    fn frames_tell_their_item_and_how_it_is_turned() {
        for (protocol, first) in [
            (ProtocolTable::mc_1_21_1(), 8),
            (ProtocolTable::mc_1_21_4(), 8),
            (ProtocolTable::mc_26_1_1(), 9),
            (ProtocolTable::mc_26_3(), 9),
        ] {
            let number = (0..)
                .find(|&number| protocol.item_name(number) == Some("diamond_sword"))
                .unwrap();
            let mut packet = Vec::new();
            if first == 9 {
                packet.extend([8, 12, 3]);
            }
            packet.extend([first, 7, 1]);
            packet.extend(varint(number as usize));
            let plain = [&packet[..], &[0, 0, first + 1, 1, 5, 255]].concat();
            let data = read(&protocol, &plain);
            assert_eq!(data.item, Some(Some("diamond_sword".into())));
            assert_eq!(data.item_rotation, Some(5));
            assert_eq!(data.facing, (first == 9).then_some(3));

            let enchanted = [&packet[..], &[1, 0, 10, 77, 88, 99, first + 1, 1, 2, 255]].concat();
            let data = read(&protocol, &enchanted);
            assert_eq!(data.item, Some(Some("diamond_sword".into())));
            assert_eq!(data.item_rotation, Some(2));

            assert_eq!(read(&protocol, &[first, 7, 0, 255]).item, Some(None));
            assert_eq!(
                read(&protocol, &[first + 1, 1, 7, 255]).item_rotation,
                Some(7)
            );
        }
    }

    #[test]
    fn names_come_without_formatting() {
        let protocol = ProtocolTable::mc_26_3();
        let mut packet = vec![0, 0, 0x22, 1, 1, 200, 2, 2, 6, 1, 10];
        // {"extra": [{"text": "§lina"}], "color": "red", "text": "Caro"}
        packet.extend(b"\x09\0\x05extra\x0a\0\0\0\x01\x08\0\x04text\0\x06\xc2\xa7lina\0");
        packet.extend(b"\x08\0\x05color\0\x03red\x08\0\x04text\0\x04Caro\0");
        packet.extend([3, 8, 1, 255]);
        assert_eq!(
            read(&protocol, &packet).custom_name,
            Some(Some("Caroina".into()))
        );
        assert_eq!(read(&protocol, &packet).sneaking, Some(true));
        assert_eq!(read(&protocol, &packet).invisible, Some(true));
        assert_eq!(read(&protocol, &[2, 6, 0, 255]).custom_name, Some(None));
        assert!(read(&protocol, &[6, 21, 0, 255]).is_empty());
        assert!(read(&protocol, &[2, 6, 1, 10, 9]).is_empty());
    }
}
