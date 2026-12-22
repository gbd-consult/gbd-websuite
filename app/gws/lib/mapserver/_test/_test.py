"""Tests for the MapServer module."""
import os


import gws
import gws.lib.mapserver as ms
from gws.test import util as u
import gws.lib.crs as crs
import gws.lib.image as image

DIR = os.path.dirname(__file__)


def create_cross():
    img = image.from_size((12, 12), color=(255, 255, 255, 255))

    block = image.from_size((4, 12), color=(0, 0, 0, 255))
    img.paste(block, where=(4, 0))

    block = image.from_size((12, 4), color=(0, 0, 0, 255))
    img.paste(block, where=(0, 4))

    output_path = f'/data/cross.png'
    img.to_path(str(output_path))
    return output_path


def create_square(color, size, crs=None, pgw_str=None):
    if color == 'red':
        c = (255, 0, 0, 125)
    elif color == 'blue':
        c = (0, 0, 255, 125)
    else:
        c = (0, 255, 0, 125)
    img = image.from_size((size, size), color=(255, 255, 255, 255))

    block = image.from_size((size, size), color=c)

    img.paste(block, where=(0, 0))

    output_path = f'/data/{color}_square_{crs}.png'
    img.to_path(str(output_path))

    if crs:
        with open(f'/data/{color}_square_{crs}.pgw', 'w') as file:
            file.write(pgw_str)

        with open(f'/data/{color}_square_{crs}.prj', 'w') as file:
            file.write(f'EPSG:{crs}')
    return output_path


def red_square_4326():
    return create_square('red', 100, 4326, '0.01\n0\n0\n-0.01\n5.005\n54.995')


def blue_square_4326():
    return create_square('blue', 100, 4326, '0.01\n0\n0\n-0.01\n5.005\n54.995')


def red_square_3857():
    return create_square('red', 100, 3857, '1113.194908\n0\n0\n-1113.194908\n557154.0514203343\n7360895.77546744')


def blue_square_3857():
    return create_square('blue', 100, 3857, '1113.194908\n0\n0\n-1113.194908\n557154.0514203343\n7360895.77546744')


def test_rendering():
    raster_image_path = create_square('red', 100)

    map = ms.new_map()

    map.add_layer(
        gws.MapServerLayerOptions(
            type=gws.MapServerLayerType.raster,
            path=str(raster_image_path),
            crs=crs.WEBMERCATOR,
        )
    )

    img = map.draw(
        bounds=gws.Bounds(
            extent=[0, 0, 100, 100],
            crs=crs.WEBMERCATOR,
        ),
        size=(100, 100),
    )
    image_original = image.from_path(f'{DIR}/red_square.png')

    assert img.compare_to(image_original) < 0.01


def test_rendering_add_layer():
    raster_image_path = create_square('red', 100)

    map = ms.new_map()

    map.add_layer_from_config(f'''
        LAYER
            TYPE RASTER
            STATUS ON
            DATA "{raster_image_path}"
            PROJECTION
                "init=epsg:3857"
            END
        END
    ''')

    img = map.draw(
        bounds=gws.Bounds(
            extent=[0, 0, 100, 100],
            crs=crs.WEBMERCATOR,
        ),
        size=(100, 100),
    )

    image_original = image.from_path(f'{DIR}/red_square.png')

    assert img.compare_to(image_original) < 0.01


def test_reprojecting():
    map = ms.new_map()

    # adjust image
    rsl_path = blue_square_4326()
    rsl_opt2 = gws.MapServerLayerOptions(type=gws.MapServerLayerType.raster, path=str(rsl_path), crs=crs.WGS84)
    map.add_layer(rsl_opt2)

    # adjust image
    rsl_path = red_square_3857()
    rsl_opt = gws.MapServerLayerOptions(type=gws.MapServerLayerType.raster, path=str(rsl_path), crs=crs.WEBMERCATOR)
    map.add_layer(rsl_opt)

    img = map.draw(
        bounds=gws.Bounds(
            extent=[(5.005 - 1) + 1, (54.995 - 1) - 1, (5.005 + 1) + 1, (54.995 + 1) - 1],
            crs=crs.WGS84,
        ),
        size=(200, 200),
    )

    image_original = image.from_path(f'{DIR}/overlay.png')

    assert img.compare_to(image_original) < 0.01


def test_reprojecting_bottom_right():
    map = ms.new_map()

    # adjust image
    rsl_path = blue_square_4326()
    rsl_opt2 = gws.MapServerLayerOptions(type=gws.MapServerLayerType.raster, path=str(rsl_path), crs=crs.WGS84)
    map.add_layer(rsl_opt2)

    # adjust image
    rsl_path = red_square_3857()
    rsl_opt = gws.MapServerLayerOptions(type=gws.MapServerLayerType.raster, path=str(rsl_path), crs=crs.WEBMERCATOR)
    map.add_layer(rsl_opt)

    img = map.draw(
        bounds=gws.Bounds(
            extent=[(5.005 - 1), (54.995 - 1), (5.005 + 1), (54.995 + 1)],
            crs=crs.WGS84,
        ),
        size=(200, 200),
    )

    image_original = image.from_path(f'{DIR}/overlay_bottom_right.png')

    assert img.compare_to(image_original) < 0.01


def test_reprojecting_crs():
    map = ms.new_map()

    # adjust image
    rsl_path = blue_square_3857()
    rsl_opt2 = gws.MapServerLayerOptions(type=gws.MapServerLayerType.raster, path=str(rsl_path), crs=crs.WEBMERCATOR)
    map.add_layer(rsl_opt2)

    # adjust image
    rsl_path = red_square_4326()
    rsl_opt = gws.MapServerLayerOptions(type=gws.MapServerLayerType.raster, path=str(rsl_path), crs=crs.WGS84)
    map.add_layer(rsl_opt)

    img = map.draw(
        bounds=gws.Bounds(
            extent=[
                (557154.0514203343 - 111319.4908) + 111319.4908,
                (7360895.77546744 - 111319.4908) - 111319.4908,
                (557154.0514203343 + 111319.4908) + 111319.4908,
                (7360895.77546744 + 111319.4908) - 111319.4908,
            ],
            # 557154.0514203343\n7360895.77546744
            crs=crs.WEBMERCATOR,
        ),
        size=(200, 200),
    )
    image_original = image.from_path(f'{DIR}/reprojecting_crs.png')

    assert img.compare_to(image_original) < 0.01


def test_vectors():
    map = ms.new_map()

    map.add_layer_from_config('''
        LAYER
        TYPE LINE
        STATUS ON
        FEATURE
            POINTS
            751539 6669003
            751539 6672326
            755559 6672326
            751539 6669003
            END
        END
        CLASS
            STYLE
            COLOR 80 150 55
            WIDTH 5
            END
        END
        END
    ''')

    img = map.draw(
        bounds=gws.Bounds(
            extent=[738040, 6653804, 765743, 6683686],
            crs=crs.WEBMERCATOR,
        ),
        size=(800, 600),
    )

    image_original = image.from_path(f'{DIR}/vectors.png')

    assert img.compare_to(image_original) < 0.01


def test_geometry_style():
    u.pg.create('test_table', {'id': 'int primary key', 'geom': 'geometry(LINESTRING, 4326)', 'label': 'text'})

    data = [
        {'id': 4, 'geom': 'LINESTRING(0 -5,-10 0)', 'label': 'label 4'},
        {'id': 5, 'geom': 'LINESTRING(0 0, 5 0, 2.5 5, 0 0)', 'label': 'label 5'},
    ]

    u.pg.insert('test_table', data)

    map = ms.new_map()

    style_vals = gws.StyleValues(
        fill='blue',
        stroke='green',
        stroke_width=10,
        stroke_dasharray=[20, 40, -1],
        stroke_linejoin='miter',
        stroke_miterlimit=10,
        stroke_linecap='round',
        with_geometry='all',
        offset_x=10,
        offset_y=0,
    )

    vl_opts = gws.MapServerLayerOptions(
        type=gws.MapServerLayerType.line,
        connectionType='postgres',
        connectionString=u.pg.url(),
        crs=crs.WGS84,
        dataString='geom FROM test_table USING UNIQUE id USING SRID=4326',
        style=style_vals,
    )

    map.add_layer(vl_opts)

    img = map.draw(
        bounds=gws.Bounds(
            extent=[-15, -10, 15, 10],
            crs=crs.WGS84,
        ),
        size=(800, 600),
    )
    image_original = image.from_path(f'{DIR}/geometry_style.png')

    assert img.compare_to(image_original) < 0.01


def test_label_style():
    # setup and fill pg table with vectordata
    u.pg.create('test_table', {'id': 'int primary key', 'geom': 'geometry(POINT, 4326)', 'label': 'text'})

    data = [{'id': 1, 'geom': 'POINT(0 0)', 'label': 'label 1'}, {'id': 2, 'geom': 'POINT(5 5)', 'label': 'label 2'}]

    u.pg.insert('test_table', data)

    map = ms.new_map()

    style_vals = gws.StyleValues(
        fill='blue',
        stroke='green',
        stroke_width=10,
        with_geometry='all',
        with_label='all',
        label_align='left',
        label_background='red',
        label_fill='black',
        # label_font_family='sans',
        label_font_size=30,
        # label_font_style='italic',
        # label_font_weight='bold',
        # label_line_height=100,
        # label_min_scale=1000,
        # label_max_scale=10000,
        label_offset_x=10,
        label_offset_y=10,
        label_padding=[2, 3, 4, 5],
        label_placement='start',
        label_stroke='yellow',
        label_stroke_dasharray=[5, 10, -1],
        label_stroke_linecap='round',
        label_stroke_linejoin='miter',
        label_stroke_miterlimit=10,
        label_stroke_width=10,
    )

    vl_opts = gws.MapServerLayerOptions(
        type=gws.MapServerLayerType.point,
        connectionType='postgres',
        connectionString=u.pg.url(),
        crs=crs.WGS84,
        dataString='geom FROM test_table USING UNIQUE id USING SRID=4326',
        style=style_vals,
    )

    map.add_layer(vl_opts)

    img = map.draw(
        bounds=gws.Bounds(
            extent=[-15, -10, 15, 10],
            crs=crs.WGS84,
        ),
        size=(800, 600),
    )
    image_original = image.from_path(f'{DIR}/label_style.png')

    assert img.compare_to(image_original) < 0.01


def test_marker_style():
    u.pg.create('test_table', {'id': 'int primary key', 'geom': 'geometry(LINESTRING, 4326)'})

    data = [{'id': 1, 'geom': 'LINESTRING(-10 0, 10 0)'}, {'id': 2, 'geom': 'LINESTRING(0 -5, 0 5)'}]

    u.pg.insert('test_table', data)

    map = ms.new_map()

    style_vals = gws.StyleValues(
        fill='blue',
        stroke='green',
        stroke_width=10,
        with_geometry='none',
        marker='arrow',
        marker_fill='red',
        marker_stroke_dashoffset=-25,
        marker_stroke_linecap='round',
        marker_stroke_linejoin='miter',
        marker_stroke_miterlimit=10,
        marker_size=10,
    )

    vl_opts = gws.MapServerLayerOptions(
        type=gws.MapServerLayerType.line,
        connectionType='postgres',
        connectionString=u.pg.url(),
        crs=crs.WGS84,
        dataString='geom FROM test_table USING UNIQUE id USING SRID=4326',
        style=style_vals,
    )

    map.add_layer(vl_opts)

    img = map.draw(
        bounds=gws.Bounds(
            extent=[-15, -10, 15, 10],
            crs=crs.WGS84,
        ),
        size=(800, 600),
    )
    image_original = image.from_path(f'{DIR}/marker_style.png')

    assert img.compare_to(image_original) < 0.01


def test_icon():
    create_cross()
    u.pg.create('test_table', {'id': 'int primary key', 'geom': 'geometry(POINT, 4326)', 'label': 'text'})

    data = [{'id': 1, 'geom': 'POINT(0 0)', 'label': 'label 1'}, {'id': 2, 'geom': 'POINT(5 5)', 'label': 'label 2'}]

    u.pg.insert('test_table', data)

    map = ms.new_map()

    style_vals = gws.StyleValues(
        fill='blue',
        stroke='green',
        stroke_width=10,
        with_geometry='all',
        icon='/data/cross.png',
        with_label='all',
        label_align='left',
        label_background='red',
        label_fill='black',
        # label_font_family='sans',
        label_font_size=30,
        # label_font_style='italic',
        # label_font_weight='bold',
        # label_line_height=100,
        # label_min_scale=1000,
        # label_max_scale=10000,
        label_offset_x=10,
        label_offset_y=10,
        label_padding=[2, 3, 4, 5],
        label_placement='start',
        label_stroke='yellow',
        label_stroke_dasharray=[5, 10, -1],
        label_stroke_linecap='round',
        label_stroke_linejoin='miter',
        label_stroke_miterlimit=10,
        label_stroke_width=10,
    )

    vl_opts = gws.MapServerLayerOptions(
        type=gws.MapServerLayerType.point,
        connectionType='postgres',
        connectionString=u.pg.url(),
        crs=crs.WGS84,
        dataString='geom FROM test_table USING UNIQUE id USING SRID=4326',
        style=style_vals,
    )

    map.add_layer(vl_opts)

    img = map.draw(
        bounds=gws.Bounds(
            extent=[-15, -10, 15, 10],
            crs=crs.WGS84,
        ),
        size=(800, 600),
    )
    image_original = image.from_path(f'{DIR}/icon.png')

    assert img.compare_to(image_original) < 0.01


SVG_RED_SQUARE = '''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 20 20">
    <rect x="0" y="0" width="20" height="20" fill="#ff0000"/>
</svg>
'''


def _svg_red_square_path():
    path = gws.c.EPHEMERAL_DIR + '/mapserver_test_red_square.svg'
    gws.u.write_file(path, SVG_RED_SQUARE)
    return path


def _draw_point(map):
    return map.draw(
        bounds=gws.Bounds(extent=[-50, -50, 50, 50], crs=crs.WEBMERCATOR),
        size=(100, 100),
    ).convert('RGBA').to_array()


def test_svg_symbol():
    path = _svg_red_square_path()
    map = ms.new_map()

    map.add_layer_from_config(f'''
        LAYER
            TYPE POINT
            STATUS ON
            PROJECTION "init=epsg:3857" END
            FEATURE POINTS 0 0 END END
            CLASS
                STYLE
                    SYMBOL "{path}"
                    SIZE 20
                END
            END
        END
    ''')

    arr = _draw_point(map)

    assert tuple(arr[50, 50]) == (255, 0, 0, 255)
    assert tuple(arr[50, 45]) == (255, 0, 0, 255)
    assert arr[50, 30][3] == 0
    assert arr[5, 5][3] == 0


def _sld_with_external_graphic(href):
    return f'''<?xml version="1.0" encoding="UTF-8"?>
        <StyledLayerDescriptor version="1.0.0"
            xmlns="http://www.opengis.net/sld"
            xmlns:xlink="http://www.w3.org/1999/xlink">
            <NamedLayer>
                <Name>layer_1</Name>
                <UserStyle>
                    <FeatureTypeStyle>
                        <Rule>
                            <PointSymbolizer>
                                <Graphic>
                                    <ExternalGraphic>
                                        <OnlineResource xlink:type="simple" xlink:href="{href}"/>
                                        <Format>image/svg+xml</Format>
                                    </ExternalGraphic>
                                    <Size>20</Size>
                                </Graphic>
                            </PointSymbolizer>
                        </Rule>
                    </FeatureTypeStyle>
                </UserStyle>
            </NamedLayer>
        </StyledLayerDescriptor>
    '''


def _point_layer(map):
    return map.add_layer_from_config('''
        LAYER
            TYPE POINT
            STATUS ON
            PROJECTION "init=epsg:3857" END
            FEATURE POINTS 0 0 END END
        END
    ''')


def test_svg_symbol_in_sld():
    map = ms.new_map()
    lo = _point_layer(map)
    lo.applySLD(_sld_with_external_graphic(_svg_red_square_path()), 'layer_1')

    arr = _draw_point(map)

    assert tuple(arr[50, 50]) == (255, 0, 0, 255)
    assert arr[50, 30][3] == 0


def test_sld_external_graphic_rejects_urls_and_relative_paths():
    for href in ['http://example.com/symbol_1.svg', 'file:///data/symbol_1.svg', 'symbol_1.svg']:
        map = ms.new_map()
        lo = _point_layer(map)
        with u.raises(Exception, match='sld_external_graphic'):
            lo.applySLD(_sld_with_external_graphic(href), 'layer_1')


def test_copy_keeps_sld_external_graphic_rule():
    map = ms.new_map().copy()
    lo = _point_layer(map)
    with u.raises(Exception, match='sld_external_graphic'):
        lo.applySLD(_sld_with_external_graphic('http://example.com/symbol_1.svg'), 'layer_1')


def test_layer_type_for():
    assert ms.layer_type_for(gws.GeometryType.point) == gws.MapServerLayerType.point
    assert ms.layer_type_for(gws.GeometryType.multipoint) == gws.MapServerLayerType.point
    assert ms.layer_type_for(gws.GeometryType.multilinestring) == gws.MapServerLayerType.line
    assert ms.layer_type_for(gws.GeometryType.multipolygon) == gws.MapServerLayerType.polygon
    assert ms.layer_type_for(gws.GeometryType.geometry) is None
    assert ms.layer_type_for(None) is None


def test_draw_legend():
    map = ms.new_map()
    map.add_layer_from_config('''
        LAYER
            TYPE POLYGON
            STATUS ON
            CLASS
                NAME "class_1"
                STYLE COLOR 255 0 0 END
            END
            CLASS
                NAME "class_2"
                STYLE COLOR 0 255 0 END
            END
        END
    ''')

    img = map.draw_legend((20, 20))
    w, h = img.size()

    assert h >= 2 * 20
    arr = img.convert('RGBA').to_array()
    colors = {tuple(p) for row in arr for p in row}
    assert (255, 0, 0, 255) in colors
    assert (0, 255, 0, 255) in colors
