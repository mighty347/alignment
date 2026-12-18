"""Identify editable generated sheet content and apply saved paper-space edits."""
from __future__ import annotations

from bisect import bisect_right
from math import isfinite

from ezdxf import bbox
from ezdxf.math import Vec3

from template_models import SheetDrawingEdit


class SheetDrawingEdits:
    def __init__(self, start_ch: float, end_ch: float, edits: dict[str, SheetDrawingEdit]):
        self.sheet_key = f"{start_ch:.3f}:{end_ch:.3f}"
        self.edits = edits
        self.parts = []

    def add(self, layout, first: int, key: str, label: str, kind: str, *, anchor=None, ceiling=None):
        entities = layout[first:]
        if not entities:
            return
        if kind == "table":
            frames = [i for i, entity in enumerate(entities) if entity.dxftype() == "LWPOLYLINE"]
            if len(frames) > 1 and frames[0] == 0:
                for index, (start, end) in enumerate(zip(frames, frames[1:] + [len(entities)])):
                    part_key = key if index == 0 else f"{key}:panel:{index + 1}"
                    part_label = f"{label} ({index + 1})"
                    self._apply(layout, entities[start:end], part_key, part_label, kind, anchor, ceiling)
                return
        self._apply(layout, entities, key, label, kind, anchor, ceiling)

    def _apply(self, layout, entities, key, label, kind, anchor, ceiling):
        key = f"{self.sheet_key}:{key}"
        edit = self.edits.get(key, SheetDrawingEdit())
        anchor = Vec3(anchor) if anchor is not None else None
        cells = {}
        for i, entity in enumerate(entities):
            if kind == "table" and entity.dxftype() == "TEXT":
                cell_key = str(i)
                if cell_key in edit.text and edit.text[cell_key] != "":
                    entity.dxf.text = edit.text[cell_key]
                cells[entity.dxf.handle] = cell_key
        grid = self._edit_table_grid(entities, cells, edit) if kind == "table" else None

        # The engineering point stays fixed. Only the annotation and its leader move.
        if ceiling is not None:
            bounds = bbox.extents(entities)
            if bounds.has_data:
                self._translate(entities, 0.0, min(0.0, ceiling - bounds.extmax.y), anchor)

        if edit.hidden:
            for entity in entities:
                layout.delete_entity(entity)
            entities = []
        else:
            empty_cells = {handle for handle, key in cells.items() if edit.text.get(key) == ""}
            for entity in entities[:]:
                if entity.dxf.handle in empty_cells:
                    # Keep the cell address available for further editing.
                    entity.dxf.text = " "
            self._translate(entities, edit.dx_mm, edit.dy_mm, anchor)

        target = [entity for entity in entities if entity.dxftype() == "TEXT"] if anchor is not None else entities
        extents = bbox.extents(target)
        bounds = [extents.extmin.x, extents.extmin.y, extents.extmax.x, extents.extmax.y] if extents.has_data else None
        self.parts.append((key, label, kind, entities, cells, anchor, edit, bounds, ceiling, grid))

    @staticmethod
    def _edit_table_grid(entities, cells, edit):
        # Each generated schedule begins with its rectangular frame.
        if entities[0].dxftype() != "LWPOLYLINE" or sum(e.dxftype() == "LWPOLYLINE" for e in entities) != 1:
            return None
        frame = bbox.extents(entities[:1])
        if not frame.has_data:
            return None

        left, bottom = frame.extmin.x, frame.extmin.y
        right, top = frame.extmax.x, frame.extmax.y
        columns, rows = {left, right}, {bottom, top}
        tol = 1e-5
        for entity in entities:
            if entity.dxftype() != "LINE":
                continue
            start, end = entity.dxf.start, entity.dxf.end
            if abs(start.x - end.x) < tol and left + tol < start.x < right - tol:
                columns.add(start.x)
            if abs(start.y - end.y) < tol and abs(end.x - start.x) >= right - left - tol and bottom + tol < start.y < top - tol:
                rows.add(start.y)
        columns, rows = sorted(columns), sorted(rows)

        def resize_edges(edges, changes):
            output = [edges[0]]
            for i, (a, b) in enumerate(zip(edges, edges[1:])):
                size = changes.get(i, b - a)
                if i in changes and (not isfinite(size) or size < 2):
                    raise ValueError("A table row or column must be at least 2 mm.")
                output.append(output[-1] + size)
            return output

        new_cols = resize_edges(columns, edit.column_widths_mm)
        new_rows = resize_edges(rows, edit.row_heights_mm)

        def slot(value, edges):
            return max(0, min(len(edges) - 2, bisect_right(edges, value) - 1))

        def remap(value, edges, adjusted, index):
            a, b = edges[index:index + 2]
            c, d = adjusted[index:index + 2]
            return c + (value - a) * (d - c) / (b - a)

        def move(point):
            x, y = point[0], point[1]
            return remap(x, columns, new_cols, slot(x, columns)), remap(y, rows, new_rows, slot(y, rows))

        resizing = bool(edit.column_widths_mm or edit.row_heights_mm)
        addresses = {}
        for entity in entities:
            if entity.dxftype() == "TEXT":
                align, point, _ = entity.get_placement()
                x, y = move(point)
                row, col = slot(point.y, rows), slot(point.x, columns)
                # The title row spans the entire table.
                banner = row == len(rows) - 2
                addresses[cells[entity.dxf.handle]] = {"row": row, "column": None if banner else col}
                if resizing:
                    if banner:
                        x = new_cols[0] + (point.x - left) * (new_cols[-1] - new_cols[0]) / (right - left)
                    else:
                        entity.dxf.width *= min(1.0, (new_cols[col + 1] - new_cols[col]) / (columns[col + 1] - columns[col]))
                    entity.dxf.height *= min(1.0, (new_rows[row + 1] - new_rows[row]) / (rows[row + 1] - rows[row]))
                    entity.set_placement((x, y), align=align)
            elif resizing and entity.dxftype() == "LINE":
                entity.dxf.start, entity.dxf.end = move(entity.dxf.start), move(entity.dxf.end)
            elif resizing and entity.dxftype() == "LWPOLYLINE":
                entity.set_points([(*move(point), *point[2:]) for point in entity.get_points("xyseb")], format="xyseb")

        return {
            "cells": addresses,
            "columnWidthsMm": [b - a for a, b in zip(new_cols, new_cols[1:])],
            "rowHeightsMm": [b - a for a, b in zip(new_rows, new_rows[1:])],
        }

    @staticmethod
    def _translate(entities, dx, dy, anchor):
        if not dx and not dy:
            return
        for entity in entities:
            start_fixed = anchor is not None and entity.dxftype() == "LINE" and entity.dxf.start.isclose(anchor)
            end_fixed = anchor is not None and entity.dxftype() == "LINE" and entity.dxf.end.isclose(anchor)
            entity.translate(dx, dy, 0)
            if start_fixed:
                entity.dxf.start = anchor
            if end_fixed:
                entity.dxf.end = anchor

    def manifest(self, layout):
        indices = {entity.dxf.handle: i for i, entity in enumerate(layout)}
        return [
            {
                "id": key,
                "label": label,
                "kind": kind,
                "indices": [indices[entity.dxf.handle] for entity in entities if entity.dxf.handle in indices],
                "cells": {indices[handle]: cell for handle, cell in cells.items() if handle in indices},
                "anchorMm": {"x": anchor.x, "y": anchor.y} if anchor is not None else None,
                "boundsMm": bounds,
                "ceilingMm": ceiling,
                "applied": edit.model_dump(by_alias=True),
                "grid": grid,
            }
            for key, label, kind, entities, cells, anchor, edit, bounds, ceiling, grid in self.parts
        ]
