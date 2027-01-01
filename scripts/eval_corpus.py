#!/usr/bin/env python3
"""Nuevo banco de evaluación para Valeria Viva (sin reutilizar «La tarde caía despacio»)."""

# 64 frases nuevas y variadas (~720 palabras)
SENTENCES_64 = [
    # --- 1..12: Narración literaria (incluye palabras del diagnóstico y difíciles) ---
    "El tren de la costa se detuvo junto al puente de piedra cuando la niebla cubría el valle.",
    "Sobre el escritorio descansaba un mapa antiguo doblado con cuidado junto a la brújula de latón.",
    "A veces basta un pensamiento sereno para transformar una jornada difícil en una oportunidad valiosa.",
    "Las olas golpeaban las orillas rocosas mientras las gaviotas buscaban refugio cerca del faro.",
    "En medio del océano nocturno, la tripulación vigilaba la descarga eléctrica que iluminaba el horizonte.",
    "Sus palabras reprimidas durante meses brotaron al fin con una claridad inesperada.",
    "Desde el mirador se veían los tejados húmedos, la torre del reloj y los cipreses del cementerio.",
    "El carpintero midió dos veces la viga de roble antes de ajustar la última bisagra de la puerta.",
    "Aquella biblioteca guardaba manuscritos de medicina, mapas astronómicos y cartas de viajeros portugueses.",
    "Al amanecer, el panadero levantó la persiana metálica y el aroma de harina tostada llenó la calle.",
    "El investigador Hawkins anotó las tres variables en su cuaderno antes de repetir el experimento.",
    "La maestra explicó con paciencia el concepto de comprensión lectora a los alumnos del tercer curso.",

    # --- 13..22: Diálogo con rayas ---
    "—¿Puedes acercarme la carpeta verde? —preguntó Marta sin levantar la vista de la pantalla.",
    "—Claro, ahora mismo —respondió Lucas—; creo que la dejé junto a la impresora.",
    "—¿Seguro que no te importa esperar diez minutos más?",
    "—No te preocupes, prefiero llegar tarde antes que olvidar la llave de la oficina.",
    "—Si encuentras la caja azul en el trastero, ábrela con cuidado porque hay copas de cristal.",
    "—De acuerdo, ¿y qué hago si todavía no hay respuesta del ayuntamiento?",
    "—No pueden obligarte a firmar el contrato sin leer antes todas las cláusulas.",
    "—Cuando te escribo un mensaje urgente, ¿por qué nunca respondes antes de cenar?",
    "—Perdona, tenía el teléfono en silencio durante la reunión con el arquitecto.",
    "—¡Menudo susto me diste al abrir la puerta sin avisar!",

    # --- 23..32: Preguntas totales (sí/no) ---
    "¿Has cerrado bien la ventana del balcón antes de salir hacia la estación?",
    "¿Te apetece que preparemos una tortilla de patatas para la cena de hoy?",
    "¿Recuerdas el nombre exacto de aquella librería pequeña del barrio antiguo?",
    "¿Llegará el paquete de Sevilla antes de las cinco de la tarde?",
    "¿Crees que el equipo podrá terminar la reforma antes del viernes?",
    "¿Sabías que las abejas orientan su vuelo gracias a la posición del sol?",
    "¿Te gustaría visitar el museo arqueológico cuando pase la lluvia?",
    "¿Queda sitio todavía en el autobús que sale a las nueve menos cuarto?",
    "¿Podemos revisar juntos las cuentas del trimestre después del almuerzo?",
    "¿Encontraste por fin las gafas que buscabas en la cocina?",

    # --- 33..42: Preguntas parciales (interrogativas) ---
    "¿Dónde guardaste los billetes del concierto de música clásica?",
    "¿Cómo logran las aves migratorias recorrer miles de kilómetros sin perder el rumbo?",
    "¿Cuándo abrirán de nuevo el jardín botánico tras las obras de mantenimiento?",
    "¿Quién dejó esta nota escrita a lápiz encima del piano?",
    "¿Cuántos libros nuevos han llegado esta semana a la sala infantil?",
    "¿Por qué cambia tanto el color del cielo durante los últimos minutos del otoño?",
    "¿Qué diferencia existe entre una estrella fugaz y un pequeño asteroide?",
    "¿Cuál de estas dos rutas atraviesa el bosque de pinos más tranquilo?",
    "¿A qué hora empieza la conferencia sobre energías renovables en el auditorio?",
    "¿Cuánto tiempo tarda en cocerse el arroz en esta olla de hierro?",

    # --- 43..50: Exclamaciones ---
    "¡Qué espectáculo tan impresionante ofrece la sierra cubierta de nieve!",
    "¡No olvides recoger el abrigo ni el paraguas antes de bajar al portal!",
    "¡Cuidado con el escalón mojado al entrar en el patio interior!",
    "¡Por fin hemos conseguido resolver el enigma que nos bloqueaba desde el lunes!",
    "¡Qué alegría volver a escuchar tu voz después de tantos meses sin vernos!",
    "¡Date prisa, que el último ferri zarpa en menos de quince minutos!",
    "¡Qué silencio tan agradable se respira junto al río al caer la tarde!",
    "¡Nunca había probado una mermelada de higos tan aromática como esta!",

    # --- 51..58: Enumeraciones ---
    "En la cesta había manzanas, peras, nueces, un tarro de miel y pan de centeno.",
    "La mochila debe llevar agua, linterna, silbato, chubasquero y un pequeño botiquín.",
    "Hemos visitado Córdoba, Granada, Cádiz, Málaga y Ronda en menos de una semana.",
    "Para el informe hacen falta datos, gráficos, conclusiones claras, anexos y fuentes verificadas.",
    "Su taller huele a madera recién cortada, barniz, serrín, cola caliente y café negro.",
    "Los pilares del proyecto son sencillez, precisión, rapidez, ahorro de energía y transparencia.",
    "En el jardín crecen lavanda, romero, tomillo, albahaca y dos rosales trepadores.",
    "Revisa el freno trasero, la cadena, la presión de las ruedas y la luz delantera.",

    # --- 59..64: Informativo / técnico / cotidiano (con difícil léxico es-ES) ---
    "El nuevo centro cultural ofrece talleres de cerámica, teatro, fotografía digital y encuadernación.",
    "Las temperaturas bajarán de forma acusada en el norte peninsular con vientos del noroeste.",
    "La estación espacial completa una vuelta alrededor de la Tierra cada noventa y dos minutos.",
    "Debes conservar el resguardo bancario durante cinco años por si solicita una revisión el ayuntamiento.",
    "La comprensión del problema exige paciencia, escucha activa y respeto hacia todas las opiniones.",
    "Nadie puede obligarte a responder de inmediato cuando necesitas tiempo para reflexionar con calma.",
]

# 12 pares mínimos castellanos (/s/ vs /θ/)
MINIMAL_PAIRS = [
    ("casa", "caza"),
    ("coser", "cocer"),
    ("siervo", "ciervo"),
    ("poso", "pozo"),
    ("sima", "cima"),
    ("tasa", "taza"),
    ("asar", "azar"),
    ("sumo", "zumo"),
    ("seda", "ceda"),
    ("seno", "ceno"),
    ("siento", "ciento"),
    ("abrasar", "abrazar"),
]

# Palabras difíciles pedidas explícitamente + palabras del diagnóstico
DIFFICULT_WORDS = [
    ("ábrela", "Si encuentras la caja azul, ábrela con cuidado."),
    ("ayuntamiento", "Mañana acudiremos al ayuntamiento para entregar el documento."),
    ("obligarte", "Nadie puede obligarte a firmar sin leer el texto."),
    ("comprensión", "Gracias por tu comprensión durante esta semana complicada."),
    ("respondes", "Cuando te escribo, ¿por qué nunca respondes al mensaje?"),
    ("orillas", "Caminamos despacio por las orillas del río al anochecer."),
    ("Hawkins", "El profesor Hawkins publicó su informe el pasado martes."),
    ("descansaba", "Sobre la mesa descansaba un cuaderno antiguo."),
    ("transformar", "Es posible transformar una idea sencilla en realidad."),
    ("reprimidas", "Sus dudas reprimidas salieron a la luz en la reunión."),
    ("océano", "El barco cruzó el océano con viento favorable."),
    ("descarga", "La descarga eléctrica iluminó toda la ladera."),
    ("pensamiento", "Un pensamiento claro evita muchos errores innecesarios."),
]

# Texto NUEVO de ~60 segundos (~155 palabras) para V1_natural, V2_expresiva, V3_rapida_1_5x
# Incluye pregunta, exclamación, enumeración y diálogo.
SAMPLE_TEXT_60S = """Cuando se apagaron las luces del teatro de Toledo, la calle todavía conservaba el rumor de la lluvia. Elena se detuvo bajo los soportales y abrió la carta que el cartero había dejado en el ayuntamiento esa misma mañana.

—¿De verdad piensas marcharte tan pronto? —le preguntó Marcos, ajustándose la bufanda.

—Todavía no lo sé —respondió ella con una sonrisa serena—. Si me voy, meteré en la maleta lo imprescindible: dos libros viejos, la libreta de dibujos, un abrigo de lana, la brújula de mi padre y ese mapa de las orillas del norte.

¡Qué extraña es la vida cuando cambia de rumbo en una sola tarde! Nadie puede obligarte a elegir antes de tiempo, pero tampoco conviene dejar una puerta cerrada por miedo.

—Mira el sobre —añadió Marcos en voz baja—. Ábrela tú primero, que yo prefiero escuchar la noticia de tu voz.

Y en aquel silencio, con la comprensión tranquila de quien ya ha decidido, Elena rompió el sello."""

# Suite amplia: extranjerismos frecuentes y nombres propios extranjeros
FOREIGN_AND_PROPER_WORDS = [
    "WhatsApp", "Google", "YouTube", "Netflix", "Spotify", "iPhone", "Android",
    "Bluetooth", "Wi-Fi", "streaming", "podcast", "marketing", "email", "software",
    "hardware", "smartphone", "app", "cloud", "startup", "feedback", "ranking",
    "parking", "camping", "catering", "running", "coaching", "spoiler", "thriller",
    "trailer", "flashback", "bestseller", "hacker", "gamer", "selfie", "weekend",
    "jazz", "rock", "show", "whisky", "sandwich", "burger", "pizza", "croissant",
    "chef", "boutique", "ballet", "gourmet", "tour", "chat", "link", "web", "zoom",
    "GitHub", "ChatGPT", "Whisper", "Hawkins", "Shakespeare", "Washington",
    "New York", "Hollywood", "Cambridge", "Oxford", "Einstein", "Turing", "Tesla",
    "Samsung", "Nintendo", "PlayStation", "BMW", "Volkswagen", "Mercedes", "Porsche",
    "Peugeot", "Twitter", "Instagram", "Facebook", "Amazon", "Apple", "Microsoft",
]

# Suite de siglas y códigos
ACRONYMS_AND_CODES = [
    "DNI", "IA", "URL", "USB", "PDF", "GPS", "HDMI", "IPC", "PIB", "IRPF", "IVA",
    "ONG", "ONU", "OTAN", "RAE", "OMS", "FMI", "BOE", "BBVA", "FBI", "CPU", "GPU",
    "RAM", "TV", "PC", "DVD", "TTS", "EE.UU.", "EEUU", "5G", "4G", "3D", "4K",
    "CO2", "H2O", "MP3", "iOS", "macOS",
]

# Suite de números, fechas, horas, moneda, decimales, unidades, ordinales, romanos
NUMBERS_AND_DATES = [
    "Cuesta 1.500 €.",
    "Pagó 12,50 € en efectivo.",
    "El valor exacto es 3,05.",
    "Solo queda 1 día de plazo.",
    "Han pasado 21 días desde entonces.",
    "Lleva 200 días viajando.",
    "Hay 21 casas en la plaza.",
    "El tren llega a las 14:30.",
    "Cenaremos a las 21:00.",
    "La fecha es el 01/01/2027.",
    "Revisión prevista el 2027-03-15.",
    "Durante el siglo XXI cambió todo.",
    "El rey Carlos V entró en la ciudad.",
    "Fuera estamos a -5 °C.",
    "Escuchar a 1,5x o 2x es rápido.",
    "Circulaba a 120 km/h por la autovía.",
    "Un descuento del 25% en libros.",
    "Obtuvo el 1.er premio del certamen.",
    "Vive en la 3.ª planta.",
    "La voz no baja de 140 Hz.",
    "Llama al 612 345 678 por la mañana.",
    "El archivo pesa 450 MB y 2 GB libres.",
    "La reunión es en la Av. de la Paz.",
    "Ver art. 12, pág. 34, aprox. 5 min.",
    "En 1 problema grave y 2 temas pendientes.",
    "Un mapa de 1.ª clase y 21 programas.",
]
